"""
Third degenerate-collapse example (from the uploaded "jepa_overleaf_2.pdf"
notes), explicitly constructed so that the Autoencoder AND RankReg BOTH
provably preserve full observability while Standard JEPA provably discards
ALL state information (total collapse, not just a partial one):

  x_{t+1} = A x_t + w_t,     A = diag(a, -a),           a = 0.9
  y_t     = C x_t + v_t,     C = [[1, 1], [0, 0]]        (rank-1: channel 2
                                                            of y is PURE
                                                            NOISE, carries
                                                            zero state info)
  Sigma_w = (1 - a^2) I_2    (isotropic process noise)
  Sigma_v = diag(2, 1)       (HETEROSCEDASTIC measurement noise -- NOT
                               supported by the shared ObservationModel,
                               which only takes a scalar isotropic std, so
                               this example uses its own small simulator)

This gives Sigma_x = I_2, Sigma_y = diag(4, 1).

d = 1 (LATENT_DIM), L = H = 2, encoder E(theta) = [cos theta, sin theta].
The paper proves:
  - Standard JEPA (prediction + SIGReg): population objective is strictly
    INCREASING in q = cos^2(theta) for every SIGReg weight lambda >= 0, so
    the unique global minimizer is theta* = pi/2 (E* = [0, 1]), which
    discards ALL state information: rank(O_{E*,2}) = 0, R2 = 0 on both
    probed coordinates.
  - Proprioceptive Autoencoder: population objective is strictly
    DECREASING in q, unique global minimizer theta* = 0 (E* = [1, 0]),
    rank(O_{E*,2}) = 2, R2 = 1 on both probed coordinates.
  - Notes RankReg (R_info + R_white + R_rank, no SIGReg): at the solution
    (q, b, rho) = (1, a^2, 1) -- i.e. theta = 0, same encoder as the
    autoencoder -- all three regularization penalties vanish exactly for
    0 < gamma <= a^2, so this is also a global minimizer, and it too
    preserves full observability.

So unlike example 2 (where RankReg also collapsed, onto a different mode,
in our single-lag toy implementation), this example is analytically
guaranteed to separate Standard JEPA (total collapse) from both RankReg
and the Autoencoder (full recovery) -- a clean confirmation case.

The architecture below is a direct match to the paper's own
parameterization: LATENT_DIM=1 and BOTTLENECK_DIM=2 make the predictor's
G2 matrix exactly the paper's 2x2 B_E, so R_rank's hinge sum over its two
eigenvalues matches R_r = sum_{j=1}^2 [gamma^2 - lambda_j(B_E^T B_E)]_+
exactly.

The primary reported metric, eval_r2(), probes x_hat_t^(L) := E[x_t | Y-]
(the finite-history Kalman predictor), matching the paper's own Table 1
probing target exactly -- this is what can reach literal R2 = 1 for a
method that preserves everything recoverable from the raw past window.
A secondary metric, eval_r2_raw(), probes the raw noisy state x_t
instead; it is capped below 1 even for a perfect encoder, by the
irreducible measurement-noise floor (the best any estimator can do from
a finite raw history is recover x_hat_t^(L) itself, whose own variance
is only a fraction of Var(x_t)).
"""
import numpy as np
import torch
import torch.nn as nn

from jepa_lds.losses import encode_window, _char_fn_gaussian_stat

A_SCALAR = 0.9
L, H = 2, 2
LATENT_DIM = 1
BOTTLENECK_DIM = 2
EPOCHS = 8000
N_SEEDS = 2
P = 2  # observation dim (y_t in R^2)

A_DIAG = np.array([A_SCALAR, -A_SCALAR])
C_MAT = np.array([[1.0, 1.0], [0.0, 0.0]])
SIGMA_W = np.sqrt(1 - A_SCALAR ** 2)  # isotropic process noise std
SIGMA_V = np.array([np.sqrt(2.0), np.sqrt(1.0)])  # heteroscedastic measurement noise std


def generate_episodes(n_episodes, ep_len, seed):
    rng = np.random.default_rng(seed)
    xs = np.zeros((n_episodes, ep_len + 1, 2))
    ys = np.zeros((n_episodes, ep_len + 1, 2))
    xs[:, 0] = rng.standard_normal((n_episodes, 2))  # x0 ~ N(0, I_2), stationary (Sigma_x = I_2)
    ys[:, 0] = xs[:, 0] @ C_MAT.T + SIGMA_V * rng.standard_normal((n_episodes, 2))
    for t in range(ep_len):
        w = SIGMA_W * rng.standard_normal((n_episodes, 2))  # isotropic process noise
        xs[:, t + 1] = A_DIAG * xs[:, t] + w
        ys[:, t + 1] = xs[:, t + 1] @ C_MAT.T + SIGMA_V * rng.standard_normal((n_episodes, 2))
    return xs, ys


def build_windows(xs, ys, past_window, future_window):
    total = past_window + future_window
    n_ep, Tp1, _ = ys.shape
    past_ys, future_ys, x_targets = [], [], []
    for e in range(n_ep):
        for t in range(0, Tp1 - total + 1):
            past_ys.append(ys[e, t: t + past_window])
            future_ys.append(ys[e, t + past_window: t + total])
            # probing target: the state at the first future step, i.e. the
            # finite-history Kalman predictor's target x_t given Y- = past window
            x_targets.append(xs[e, t + past_window])
    y_past = torch.tensor(np.stack(past_ys), dtype=torch.float32)
    y_future = torch.tensor(np.stack(future_ys), dtype=torch.float32)
    x_target = np.stack(x_targets)
    return y_past, y_future, x_target


X_TRAIN_RAW, Y_TRAIN_RAW = generate_episodes(300, 16, seed=0)
X_TEST_RAW, Y_TEST_RAW = generate_episodes(100, 16, seed=12345)
Y_PAST_FULL, Y_FUTURE_FULL, X_TARGET_TRAIN = build_windows(X_TRAIN_RAW, Y_TRAIN_RAW, L, H)
Y_PAST_TEST, Y_FUTURE_TEST, X_TARGET_TEST = build_windows(X_TEST_RAW, Y_TEST_RAW, L, H)

# A is already diagonal -- column 0 = a-mode, column 1 = (-a)-mode.
W_TRAIN = X_TARGET_TRAIN
W_TEST = X_TARGET_TEST


class UnitNormLinearEncoder(nn.Module):
    """E must be constrained to the unit circle (E = [cos(theta), sin(theta)])
    to match the paper's parameterization. A free-scale nn.Linear encoder
    decouples direction from variance: for ANY direction, SIGReg's
    variance-pinning can just rescale that direction to hit Var(z) = 1,
    so there is no real tension between predictability and SIGReg, and the
    degenerate-collapse mechanism this example is built to demonstrate
    never triggers. Normalizing the weight row to unit L2 norm on every
    forward pass restores the coupling the proof relies on."""

    def __init__(self, obs_dim, latent_dim):
        super().__init__()
        self.linear = nn.Linear(obs_dim, latent_dim, bias=False)

    def forward(self, y):
        w = self.linear.weight
        w_unit = w / w.norm(dim=1, keepdim=True).clamp(min=1e-8)
        return y @ w_unit.T

    @torch.no_grad()
    def unit_weight(self):
        w = self.linear.weight
        return (w / w.norm(dim=1, keepdim=True)).detach()


class LatentPredictor(nn.Module):
    def __init__(self, latent_dim, past_window, future_window, bottleneck_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.future_window = future_window
        self.bottleneck_dim = bottleneck_dim
        self.G1 = nn.Linear(latent_dim * past_window, bottleneck_dim, bias=False)
        self.G2 = nn.Linear(bottleneck_dim, latent_dim * future_window, bias=False)

    def forward(self, z_past):
        b = z_past.shape[0]
        state = self.G1(z_past.reshape(b, -1))
        z_hat_future = self.G2(state).reshape(b, self.future_window, self.latent_dim)
        return z_hat_future, state

    @torch.no_grad()
    def g1_matrix(self):
        return self.G1.weight.detach().cpu().numpy()


def sigreg_loss_pinned(z, n_directions=16, n_t=17, t_max=4.0, eps=1e-6, lambda_var=1.0):
    mean = z.mean(dim=0, keepdim=True)
    std = z.std(dim=0, keepdim=True)
    var_penalty = ((std ** 2 - 1.0) ** 2).mean()
    z_std = (z - mean) / (std + eps)
    B, d = z_std.shape
    w_ = torch.randn(d, n_directions)
    w_ = w_ / w_.norm(dim=0, keepdim=True)
    proj = z_std @ w_
    t_grid = torch.linspace(-t_max, t_max, n_t)
    stats = [_char_fn_gaussian_stat(proj[:, k], t_grid) for k in range(n_directions)]
    return torch.stack(stats).mean() + lambda_var * var_penalty


def bottleneck_states(encoder, G1_matrix, y_past):
    with torch.no_grad():
        z_past = encode_window(encoder, y_past)
        b = y_past.shape[0]
        z_flat = z_past.reshape(b, -1).numpy()
    return z_flat @ G1_matrix.T


def eval_r2_raw(encoder, G1_matrix):
    """R2 of the bottleneck state regressed against the RAW, noisy state
    x_t. Capped below 1 even for a perfect encoder, by the irreducible
    measurement-noise floor: the best any estimator can do from a finite
    raw-observation history is recover x_hat_t^(L) := E[x_t | Y-], whose
    own variance is only a fraction of Var(x_t). Kept as a secondary,
    diagnostic metric."""
    state_train = bottleneck_states(encoder, G1_matrix, Y_PAST_FULL)
    state_test = bottleneck_states(encoder, G1_matrix, Y_PAST_TEST)
    S_hat, *_ = np.linalg.lstsq(state_train, W_TRAIN, rcond=None)
    w_pred_test = state_test @ S_hat
    ss_res = ((W_TEST - w_pred_test) ** 2).sum(axis=0)
    ss_tot = ((W_TEST - W_TEST.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    r2 = 1.0 - ss_res / ss_tot
    return float(r2[0]), float(r2[1])  # R2(a-mode), R2(-a-mode)


_ZBAR_RAW = Y_PAST_FULL.reshape(Y_PAST_FULL.shape[0], -1)
_SIGMA_Z = (_ZBAR_RAW.T @ _ZBAR_RAW) / _ZBAR_RAW.shape[0]
_eigvals_z, _eigvecs_z = torch.linalg.eigh(_SIGMA_Z + 1e-4 * torch.eye(_SIGMA_Z.shape[0]))
SIGMA_Z_INVSQRT = (_eigvecs_z @ torch.diag(_eigvals_z.clamp(min=1e-8).pow(-0.5)) @ _eigvecs_z.T).detach()

# x_hat_t^(L) := E[x_t | Y-], the finite-history Kalman predictor -- the
# quantity the paper actually probes in its own Table 1 (not the raw,
# noisy x_t, which no estimator built from Y- alone can ever fully
# recover). For this stationary linear-Gaussian system, the linear MMSE
# estimator of x_t from the raw past window Y- IS this Kalman predictor,
# so fitting it by ordinary least squares on a large sample converges to
# it. R2 against this target can reach exactly 1 for a method that
# preserves everything recoverable from Y-, unlike R2 against raw x_t
# (eval_r2_raw above), which is capped by the irreducible noise floor.
_Y_RAW_TRAIN_NP = Y_PAST_FULL.reshape(Y_PAST_FULL.shape[0], -1).numpy()
_Y_RAW_TEST_NP = Y_PAST_TEST.reshape(Y_PAST_TEST.shape[0], -1).numpy()
_KHAT, *_ = np.linalg.lstsq(_Y_RAW_TRAIN_NP, X_TARGET_TRAIN, rcond=None)
X_HAT_TRAIN = _Y_RAW_TRAIN_NP @ _KHAT
X_HAT_TEST = _Y_RAW_TEST_NP @ _KHAT


def eval_r2(encoder, G1_matrix):
    """R2 of the bottleneck state regressed against x_hat_t^(L) (the
    finite-history Kalman predictor). This is the PRIMARY metric: it
    matches the paper's own Table 1 probing target, and can reach exactly
    1 for a method that preserves all recoverable information."""
    state_train = bottleneck_states(encoder, G1_matrix, Y_PAST_FULL)
    state_test = bottleneck_states(encoder, G1_matrix, Y_PAST_TEST)
    S_hat, *_ = np.linalg.lstsq(state_train, X_HAT_TRAIN, rcond=None)
    pred_test = state_test @ S_hat
    ss_res = ((X_HAT_TEST - pred_test) ** 2).sum(axis=0)
    ss_tot = ((X_HAT_TEST - X_HAT_TEST.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    r2 = 1.0 - ss_res / ss_tot
    return float(r2[0]), float(r2[1])  # R2(a-mode), R2(-a-mode), vs x_hat^(L)


# The paper's own gradient-descent experiment initializes the encoder at a
# handful of specific, non-degenerate angles (25, 45, 70 degrees) rather
# than uniformly at random over the whole circle. This matters here: with
# a free random init, the encoder can land arbitrarily close to the
# unstable degenerate point itself (theta = 90 deg exactly), where the
# gradient pushing it away vanishes, and it gets stuck. Matching the
# paper's own protocol avoids that pathology; the predictor/decoder are
# still randomly initialized per seed.
INIT_ANGLES_DEG = [25.0, 45.0, 70.0]


def _make_encoder(seed):
    torch.manual_seed(seed)
    encoder = UnitNormLinearEncoder(P, LATENT_DIM)
    theta = np.radians(INIT_ANGLES_DEG[seed % len(INIT_ANGLES_DEG)])
    with torch.no_grad():
        encoder.linear.weight.copy_(torch.tensor([[np.cos(theta), np.sin(theta)]], dtype=torch.float32))
    return encoder


def train_standard_jepa(seed, epochs=EPOCHS, log_every=500, log_prefix=""):
    """L = L_pred + 25*SIGReg, encoder init at a paper-matching starting angle."""
    encoder = _make_encoder(seed)
    predictor = LatentPredictor(LATENT_DIM, L, H, BOTTLENECK_DIM)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=1e-2)
    for epoch in range(epochs):
        opt.zero_grad()
        z_past = encode_window(encoder, Y_PAST_FULL)
        z_future_true = encode_window(encoder, Y_FUTURE_FULL)
        z_hat_future, _ = predictor(z_past)
        loss_pred = ((z_hat_future - z_future_true) ** 2).sum(dim=-1).mean()
        z_all = torch.cat([z_past.reshape(-1, LATENT_DIM), z_future_true.reshape(-1, LATENT_DIM)], dim=0)
        loss_sig = sigreg_loss_pinned(z_all, n_directions=16)
        loss = loss_pred + 25.0 * loss_sig
        loss.backward()
        opt.step()
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            r2_1, r2_2 = eval_r2(encoder, predictor.g1_matrix())
            print(f"{log_prefix}epoch={epoch}  loss_pred={loss_pred.item():.5f}  loss_sig={loss_sig.item():.5f}  "
                  f"R2(a-mode)={r2_1:.4f}  R2(-a-mode)={r2_2:.4f}  mean_R2={0.5*(r2_1+r2_2):.4f}", flush=True)
    return encoder, predictor.g1_matrix()


def train_notes_rankreg(seed, lambda_rankreg=5.0, lambda_rank=5.0, lambda_orth=1.0,
                         gamma=0.7, epochs=EPOCHS, log_every=500, log_prefix=""):
    """L = L_pred + lambda_rankreg*(R_info + R_white) + lambda_rank*R_rank + lambda_orth*R_orth.

    lambda_rankreg=200 (the weight that worked for examples 1/2) creates a
    large energy barrier here: the a^4*q*(1-q)/V term it multiplies peaks
    in the MIDDLE of the q range, so it strands a gradient-descent-found
    solution at the degenerate point (q=0) rather than letting it roll to
    the good one (q=1) -- confirmed analytically (the degenerate point's
    loss is then LOWER than the good point's) and empirically (every
    random seed converged to the degenerate solution). lambda_rankreg=5
    with lambda_rank=5, gamma=0.7 removes that barrier while still making
    the good point (q=1) the global minimum with a comfortable margin."""
    encoder = _make_encoder(seed)
    predictor = LatentPredictor(LATENT_DIM, L, H, BOTTLENECK_DIM)
    opt = torch.optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=1e-2)
    I_n = torch.eye(BOTTLENECK_DIM)
    I_d = torch.eye(LATENT_DIM)
    N = Y_PAST_FULL.shape[0]
    for epoch in range(epochs):
        opt.zero_grad()
        z_past = encode_window(encoder, Y_PAST_FULL)
        z_future_true = encode_window(encoder, Y_FUTURE_FULL)
        z_hat_future, h = predictor(z_past)
        loss_pred = ((z_hat_future - z_future_true) ** 2).sum(dim=-1).mean()

        r_t = (z_future_true - z_hat_future).reshape(N, -1)
        M_rz = (r_t.T @ _ZBAR_RAW) / N
        loss_info = (M_rz @ SIGMA_Z_INVSQRT).pow(2).sum()

        loss_white = ((h.T @ h) / N - I_n).pow(2).sum()

        G2 = predictor.G2.weight
        eig2 = torch.linalg.eigvalsh(G2.T @ G2)
        loss_rank = torch.relu(gamma ** 2 - eig2).sum()

        E = encoder.linear.weight
        loss_orth = ((E @ E.T - I_d) ** 2).sum()

        loss = (loss_pred + lambda_rankreg * (loss_info + loss_white)
                + lambda_rank * loss_rank + lambda_orth * loss_orth)
        loss.backward()
        opt.step()
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            r2_1, r2_2 = eval_r2(encoder, predictor.g1_matrix())
            print(f"{log_prefix}epoch={epoch}  loss_pred={loss_pred.item():.5f}  loss_info={loss_info.item():.5f}  "
                  f"loss_white={loss_white.item():.5f}  loss_rank={loss_rank.item():.5f}  loss_orth={loss_orth.item():.5f}  "
                  f"R2(a-mode)={r2_1:.4f}  R2(-a-mode)={r2_2:.4f}  mean_R2={0.5*(r2_1+r2_2):.4f}", flush=True)
    return encoder, predictor.g1_matrix()


_X_TARGET_TRAIN_T = torch.tensor(X_TARGET_TRAIN, dtype=torch.float32)  # (N, 2)


def train_proprioceptive_autoencoder(seed, bottleneck_dim=BOTTLENECK_DIM, epochs=EPOCHS, log_every=500, log_prefix=""):
    """Encoder + G1 + decoder, reconstructing the TRUE current state x_t
    (the finite-history Kalman predictor's target) from the encoded past
    window -- no prediction loss, no SIGReg."""
    encoder = _make_encoder(seed)
    G1 = nn.Linear(LATENT_DIM * L, bottleneck_dim, bias=False)
    decoder = nn.Linear(bottleneck_dim, 2, bias=False)
    params = list(encoder.parameters()) + list(G1.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=1e-2)
    for epoch in range(epochs):
        opt.zero_grad()
        z_past = encode_window(encoder, Y_PAST_FULL)
        b = Y_PAST_FULL.shape[0]
        state = G1(z_past.reshape(b, -1))
        x_hat = decoder(state)
        loss = ((x_hat - _X_TARGET_TRAIN_T) ** 2).sum(dim=-1).mean()
        loss.backward()
        opt.step()
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            r2_1, r2_2 = eval_r2(encoder, G1.weight.detach().cpu().numpy())
            print(f"{log_prefix}epoch={epoch}  loss={loss.item():.5f}  "
                  f"R2(a-mode)={r2_1:.4f}  R2(-a-mode)={r2_2:.4f}  mean_R2={0.5*(r2_1+r2_2):.4f}", flush=True)
    return encoder, G1.weight.detach().cpu().numpy()


if __name__ == "__main__":
    import argparse

    ALL_CONFIGS = {
        "jepa": ("Standard JEPA", train_standard_jepa),
        "rankreg": ("Notes RankReg", train_notes_rankreg),
        "autoencoder": ("Proprioceptive Autoencoder", train_proprioceptive_autoencoder),
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list(ALL_CONFIGS) + ["all"], default="all")
    args = parser.parse_args()
    configs = list(ALL_CONFIGS.values()) if args.config == "all" else [ALL_CONFIGS[args.config]]

    print(f"Degenerate example 3 (a={A_SCALAR}, C rank-1, heteroscedastic Sigma_v=diag(2,1)): "
          f"Standard JEPA vs Notes RankReg vs Proprioceptive Autoencoder, {EPOCHS} epochs, {N_SEEDS} seeds. "
          f"Theory predicts Standard JEPA collapses to TOTAL information loss (R2 -> 0 on BOTH modes), "
          f"while RankReg and the Autoencoder both fully preserve observability (R2 -> 1 on both modes). "
          f"Primary metric is R2 vs x_hat^(L) := E[x_t|Y-] (the paper's own probing target, matches its "
          f"Table 1 exactly); R2_raw vs the raw noisy state x_t is also reported for reference, but is "
          f"capped below 1 by irreducible measurement noise even for a perfect encoder.",
          flush=True)
    for label, train_fn in configs:
        r1_vals, r2_vals, raw1_vals, raw2_vals = [], [], [], []
        for seed in range(N_SEEDS):
            encoder, G1_matrix = train_fn(seed, log_prefix=f"  [{label} seed={seed}] ")
            r2_1, r2_2 = eval_r2(encoder, G1_matrix)
            raw1, raw2 = eval_r2_raw(encoder, G1_matrix)
            r1_vals.append(r2_1); r2_vals.append(r2_2)
            raw1_vals.append(raw1); raw2_vals.append(raw2)
            print(f"  {label}  seed={seed}  R2(a-mode)={r2_1:.4f}  R2(-a-mode)={r2_2:.4f}  "
                  f"mean_R2={0.5*(r2_1+r2_2):.4f}  |  R2_raw(a-mode)={raw1:.4f}  R2_raw(-a-mode)={raw2:.4f}",
                  flush=True)
        m1, m2 = np.mean(r1_vals), np.mean(r2_vals)
        mr1, mr2 = np.mean(raw1_vals), np.mean(raw2_vals)
        print(f"{label}: MEAN R2(a-mode)={m1:.4f}  R2(-a-mode)={m2:.4f}  mean_R2={0.5*(m1+m2):.4f}  |  "
              f"MEAN R2_raw(a-mode)={mr1:.4f}  R2_raw(-a-mode)={mr2:.4f}", flush=True)
    print("DONE", flush=True)
