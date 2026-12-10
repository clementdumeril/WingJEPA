"""JEPA-type latent world model (docs/model_design.md): TCN encoder, GRU predictor, decoder.

  past: states (B, H, 9) --encoder--> z (B, D)
  (the encoder sees neither the controls nor the wind, as in SkyJEPA, whose state encoder reads the states only
  and whose action encoder meets them in the predictor (eq. 7-8))
  z_k, input_k (controls + wind held constant) --predictor--> z_{k+1}
  z_k --decoder--> state (B, 9)
The decoder is the "head": black box (model A, MLP) or physics head (model C, models/physics.py).

v2 (docs/model_design.md, section 11): 2 s of past (H = 40) and an encoder that sees all of it (dilations
1, 2, 4, 8, 16: receptive field 63 steps); known aircraft mass and inertias, added to the past summary
before the last encoder layer (n_ctx = 5). v1: H = 10, dilations 1, 2, 4, no aircraft input.

Options aimed at the command response of the latent model (all off by default):
  predictor="affine"  control-affine predictor z_{k+1} = z_k + f(z_k, w_k) + B(z_k) a_k (AffinePredictor), in place
                      of the GRU: the command enters linearly, through a gain matrix read from the latent.
  target_window Ht    the JEPA targets encode only the last Ht states of each future window.
  head="residual"     control for the physics head: same inputs and integration, no equations of motion.
                      head_inputs: the inputs it reads at each step, among z (latent), s (carried state) and
                      u (commands + wind), default "zsu"; "zs", "zu", "su" are the ablations of each input.
  head="mlpu"         MLP decoder that also reads the commands: state_{k+1} = MLP(z_{k+1}, u_k), no carried state,
                      no start from the measured state (the black-box decoder with the commands put back).
  n_inv > 0           inverse-dynamics network g (training only, InverseDynamics): the command u_k read back from
                      the encoder latents of the true windows ending at k and k+1 and the previous command.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from wingjepa.data.windows import N_CTRL, N_FEAT, N_STATE, N_WIND


class CausalBlock(nn.Module):
    """Dilated causal 1D convolution + activation + residual connection."""

    def __init__(self, c_in, c_out, k, d):
        super().__init__()
        self.pad = (k - 1) * d                      # left padding only: never the future
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=d)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):                           # x : (B, C, H)
        y = F.gelu(self.conv(F.pad(x, (self.pad, 0))))
        return y + self.skip(x)


def causal_tcn(c, channels, k, dilations):
    blocks = []
    for ch, d in zip(channels, dilations):
        blocks.append(CausalBlock(c, ch, k, d))
        c = ch
    return nn.Sequential(*blocks)


class TCNEncoder(nn.Module):
    """Causal TCN over the past states; its last step, joined by the aircraft parameters if n_ctx > 0, gives z."""

    def __init__(self, n_in=16, channels=(16, 16, 32), k=3, dilations=(1, 2, 4), z_dim=32, n_ctx=0):
        super().__init__()
        self.n_in = n_in
        self.tcn = causal_tcn(n_in, channels, k, dilations)
        self.out = nn.Linear(channels[-1] + n_ctx, z_dim)
        self.receptive_field = 1 + (k - 1) * sum(dilations)

    def forward(self, past, ctx=None):              # past : (B, H, n_in) ; ctx : (B, n_ctx), constant over the flight
        h = self.tcn(past[:, :, :self.n_in].transpose(1, 2))[:, :, -1]          # last step
        if ctx is not None:
            h = torch.cat([h, ctx], -1)
        return self.out(h)


class EnvEncoder(nn.Module):
    """Environment encoder: the radar image of one step (n_env values in [0, 1]) -> env_dim features, joined to
    the aircraft context of the state encoder. Part of the trunk (trained, frozen and reused with it)."""

    def __init__(self, n_env, env_dim=16, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_env, hidden), nn.GELU(), nn.Linear(hidden, env_dim))

    def forward(self, e):
        return self.net(e)


def _cat(*parts):
    parts = [p for p in parts if p is not None]
    return torch.cat(parts, -1) if parts else None


class GRUPredictor(nn.Module):
    """act_channels: action encoder of SkyJEPA (Enc_phi, eq. 7-8 of the paper), a causal TCN over the
    commands; at each step the GRU receives the encoding of the command window ending at that step
    instead of the raw command. Part of the predictor, so that it is trained, frozen and reused with it."""

    def __init__(self, n_in=N_CTRL + N_WIND, z_dim=32, act_channels=None, k=3, dilations=(1, 2, 4)):
        super().__init__()
        self.act = causal_tcn(N_CTRL, act_channels, k, dilations) if act_channels else None
        if act_channels:
            n_in += act_channels[-1] - N_CTRL
        self.cell = nn.GRUCell(n_in, z_dim)

    def inputs(self, seq, H, U):
        """GRU inputs of steps t..t+T-1. U: raw future inputs (B, T, 7); with the action encoder, the
        command part becomes Enc_phi of the commands applied up to each step (B, T, C + N_WIND)."""
        if self.act is None:
            return U
        cmd = seq[:, :-1, N_STATE:N_STATE + N_CTRL].transpose(1, 2)    # command of step k applied from k to k+1
        za = self.act(cmd)[:, :, H - 1:].transpose(1, 2)               # windows ending at t..t+T-1
        return torch.cat([za, U[:, :, N_CTRL:]], -1)

    def forward(self, z, u):                        # z : (B, D), u : (B, 7)
        return self.cell(u, z)

    def rollout(self, z, U):                        # U : (B, T, 7) -> (B, T, D) = z_{t+1..t+T}
        out = []
        for k in range(U.shape[1]):
            z = self.cell(U[:, k], z)
            out.append(z)
        return torch.stack(out, 1)


class AffinePredictor(nn.Module):
    """Control-affine predictor, same inputs and interface as GRUPredictor (action encoder included):
      z_{k+1} = z_k + f(z_k, w_k) + B(z_k) a_k
    a_k (n_a): the action-encoder output of step k (raw normalized commands without the action encoder);
    w_k (3): the wind; f: MLP (z_dim + 3 -> f_hidden -> z_dim); B: MLP (z_dim -> b_hidden -> z_dim x n_a), so that
    B(z) = B_0 + a combination of b_hidden learned gain matrices, weighted by functions of z. The command reaches
    z_{k+1} linearly, through a gain
    read from the current latent, as in the control-affine form of flight dynamics; the GRU instead mixes it
    with z through its gates. Last layers of f and B start at zero: the untrained predictor is z_{k+1} = z_k.
    Size with z_dim 24, the action encoder 4,4,8 and the defaults f_hidden 16, b_hidden 8: 2784 (f 856,
    B 1928) + 248 (action encoder) = 3032, against 2664 + 248 = 2912 for the GRU."""

    def __init__(self, n_in=N_CTRL + N_WIND, z_dim=32, act_channels=None, k=3, dilations=(1, 2, 4), f_hidden=16,
                 b_hidden=8):
        super().__init__()
        assert n_in == N_CTRL + N_WIND, "the affine predictor reads the commands and the wind only"
        self.act = causal_tcn(N_CTRL, act_channels, k, dilations) if act_channels else None
        self.n_a, self.z_dim = (act_channels[-1] if act_channels else N_CTRL), z_dim
        self.f = nn.Sequential(nn.Linear(z_dim + N_WIND, f_hidden), nn.GELU(), nn.Linear(f_hidden, z_dim))
        self.B = nn.Sequential(nn.Linear(z_dim, b_hidden), nn.GELU(), nn.Linear(b_hidden, z_dim * self.n_a))
        for last in (self.f[-1], self.B[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    inputs = GRUPredictor.inputs                    # same inputs (action encoder of the commands + wind)

    def forward(self, z, u):                        # z : (B, D), u : (B, n_a + 3), commands first, wind last
        a, w = u[:, :self.n_a], u[:, self.n_a:]
        Bz = self.B(z).view(-1, self.z_dim, self.n_a)
        return z + self.f(torch.cat([z, w], -1)) + (Bz @ a[:, :, None])[:, :, 0]

    def rollout(self, z, U):                        # U : (B, T, n_a + 3) -> (B, T, D) = z_{t+1..t+T}
        out = []
        for k in range(U.shape[1]):
            z = self(z, U[:, k])
            out.append(z)
        return torch.stack(out, 1)


class InverseDynamics(nn.Module):
    """Inverse-dynamics network g (training only, --lambda-inv of scripts/train_a.py): normalized command u_k from
    the encoder latents z_k, z_{k+1} of the TRUE state windows ending at k and k+1, and the previous command
    u_{k-1}. u_{k-1} gives the persistent part of the command for free, so the latents must hold the change
    of the command, i.e. its effect on the state between k and k+1."""

    def __init__(self, z_dim=32, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * z_dim + N_CTRL, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, N_CTRL))

    def forward(self, z0, z1, u_prev):              # (B, ..., D), (B, ..., D), (B, ..., 4) -> (B, ..., 4)
        return self.net(torch.cat([z0, z1, u_prev], -1))


class ResidualHead(nn.Module):
    """Control for the physics head: same inputs (latent z_k, current state, commands and wind), same start
    from the measured state and same step-by-step integration, but NO equations of motion: the next normalized
    state is s_{k+1} = s_k + out_scale * MLP(z_k, s_k, u_k). Separates what the physics head gains from Newton-Euler
    from what it gains from reading (s_k, u_k) and being re-anchored on the measured state."""

    def __init__(self, z_dim=32, hidden=64, out_scale=0.1, inputs="zsu"):
        super().__init__()
        if not inputs or set(inputs) - set("zsu") or len(set(inputs)) != len(inputs):
            raise ValueError(f"head inputs {inputs!r}: a subset of z, s, u, such as zsu, zs, zu or su")
        self.out_scale, self.inputs = out_scale, inputs
        n_in = sum({"z": z_dim, "s": N_STATE, "u": N_CTRL + N_WIND}[c] for c in inputs)
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, N_STATE))

    def forward(self, zs, s0, U, ac=None):
        """zs (B, T, D): latents at the start of each step; s0 (B, 9): last observed state, normalized;
        U (B, T, 7): normalized future inputs -> predicted states (B, T, 9), raw outputs (B, T, 9).
        Only the inputs listed in self.inputs are read (the integration from s0 is always kept)."""
        s, out, raws = s0, [], []
        for k in range(U.shape[1]):
            x = dict(z=zs[:, k], s=s, u=U[:, k])
            raw = self.net(torch.cat([x[c] for c in self.inputs], -1))
            s = s + self.out_scale * raw
            out.append(s)
            raws.append(raw)
        return torch.stack(out, 1), torch.stack(raws, 1)


class MLPDecoder(nn.Module):
    def __init__(self, z_dim=32, hidden=64, n_out=N_STATE):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, z):
        return self.net(z)


def sigreg(z, n_proj=256, n_knots=17, t_max=5.0):
    """SIGReg (LeJEPA, Balestriero & LeCun 2025): pushes the distribution of the z in a batch towards an
    isotropic Gaussian. Random projections; for each one, Epps-Pulley statistic: gap between the
    empirical characteristic function and that of N(0, 1), weighted by exp(-t^2/2)."""
    N, D = z.shape
    A = torch.randn(D, n_proj, device=z.device)
    A = A / A.norm(dim=0, keepdim=True)
    t = torch.linspace(-t_max, t_max, n_knots, device=z.device)
    w = torch.exp(-0.5 * t**2)
    x = (z @ A).unsqueeze(-1) * t                   # (N, M, K)
    ecf_re, ecf_im = torch.cos(x).mean(0), torch.sin(x).mean(0)   # (M, K)
    err = ((ecf_re - w) ** 2 + ecf_im**2) * w
    return torch.trapezoid(err, t, dim=-1).mean() * N


# nominal aircraft of --aircraft-input 1 (the Ultra Stick 120, archive/ultrastick/configs/ultrastick120.yaml): the
# parameters are given as relative deviations from these values, unless the run stored ac_norm
NOMINAL_AIRCRAFT = (6.804, 0.672485702, 0.889416574, 1.57817209, -0.759258051)


def set_aircraft_norm(module, ac_norm):
    """Aircraft-input normalization of a model (WorldModel, MLPDirect): ac_norm = {"mean": [5], "std": [5]}, the
    statistics of the training flights stored in config.json by scripts/train_a.py, or None for the runs made
    before it (Ultra Stick nominal). Buffers outside the state dict: rebuilt from the config."""
    module.register_buffer("ac_nominal", torch.tensor(NOMINAL_AIRCRAFT), persistent=False)
    for k in ("mean", "std"):
        v = None if ac_norm is None else torch.tensor(ac_norm[k], dtype=torch.float32)
        module.register_buffer(f"ac_{k}", v, persistent=False)


def aircraft_input(module, ac):
    """Aircraft parameters (B, 5) -> model input (B, 5), None without aircraft input: standardized with the
    training statistics (ac_norm), or, for the older runs, relative deviation from the Ultra Stick nominal / 0.3
    (for the advanced_plane, about -2.8 with a small spread, and Ixz constant)."""
    if not module.n_ctx:
        return None
    if module.ac_mean is not None:
        return (ac[:, :5] - module.ac_mean) / module.ac_std
    return (ac[:, :5] / module.ac_nominal - 1) / 0.3


class WorldModel(nn.Module):
    """head = "mlp" (black-box decoder), "physics" (physics head, prior and norm required) or "residual" (same
    inputs and integration as the physics head, without the equations of motion: ResidualHead).
    correction, param_bound: kind of physics correction (models/physics.py: "free" or "param").
    act_channels: the predictor receives the commands through an action encoder (SkyJEPA's Enc_phi).
    predictor: "gru" (GRUPredictor) or "affine" (AffinePredictor).
    target_window: length of the windows encoded as JEPA targets (default 0: H, the context length).
    n_priv > 0: asymmetric JEPA, a separate target encoder reads the clean future windows and n_priv privileged
    simulator parameters (training only: in use, only the encoder, the predictor and the head run).
    n_inv > 0: inverse-dynamics network of that hidden width (training only, InverseDynamics).
    ac_norm: mean and std of the aircraft input (set_aircraft_norm), None = Ultra Stick nominal."""

    def __init__(self, z_dim=32, tcn_channels=(16, 16, 32), k=3, dilations=(1, 2, 4), dec_hidden=64,
                 n_ctx=0, head="mlp", prior=None, norm=None, out_scale=0.1, n_sub=1, act_channels=None, n_priv=0,
                 predictor="gru", target_window=0, correction="free", param_bound=0.0, n_inv=0, ac_norm=None,
                 head_inputs="zsu", n_env=0, env_dim=16):
        super().__init__()
        self.env = EnvEncoder(n_env, env_dim) if n_env else None
        self.encoder = TCNEncoder(N_STATE, tcn_channels, k, dilations, z_dim, n_ctx + (env_dim if n_env else 0))
        self.target_encoder = TCNEncoder(N_STATE, tcn_channels, k, dilations, z_dim, n_priv) if n_priv else None
        if predictor not in ("gru", "affine"):
            raise ValueError(f"unknown predictor {predictor!r}: gru or affine")
        pred_cls = AffinePredictor if predictor == "affine" else GRUPredictor
        self.predictor = pred_cls(N_CTRL + N_WIND, z_dim, act_channels, k, dilations)
        self.inverse = InverseDynamics(z_dim, n_inv) if n_inv else None
        self.target_window = int(target_window or 0)
        self.n_ctx, self.head = n_ctx, head
        set_aircraft_norm(self, ac_norm)
        if head == "mlp":
            self.decoder = MLPDecoder(z_dim, dec_hidden)
        elif head == "mlpu":
            self.decoder = MLPDecoder(z_dim + N_CTRL + N_WIND, dec_hidden)
        elif head == "residual":
            self.decoder = ResidualHead(z_dim, dec_hidden, out_scale, head_inputs)
        elif head == "physics":
            from wingjepa.models.physics import PhysicsHead
            self.decoder = PhysicsHead(prior, norm.mean, norm.std, z_dim, dec_hidden, out_scale, n_sub,
                                       correction=correction, param_bound=param_bound)
        else:
            raise ValueError(f"unknown head {head!r}: mlp, mlpu, physics or residual")

    def ctx(self, ac):
        """Aircraft parameters (B, 5) -> encoder input (aircraft_input)."""
        return aircraft_input(self, ac)

    def context(self, ac, env):
        """Encoder context: aircraft input (if any) and encoded environment env (B, n_env) (if any), or None."""
        return _cat(self.ctx(ac), None if self.env is None else self.env(env))

    def encode(self, past, ac=None):
        """past : (B, H, 16 + n_env) normalized window (states, commands, wind, then the radar image) -> z (B, D).
        The environment enters through the radar image of the last past step."""
        env = past[:, -1, N_FEAT:] if self.env is not None else None
        return self.encoder(past[:, :, :N_STATE], self.context(ac, env))

    @staticmethod
    def future_inputs(seq, H, hold_wind=True):
        """Predictor inputs for the future steps: controls actually applied, and estimated wind
        HELD CONSTANT at its last known value (in use, the future wind is not known).
        hold_wind=False: the wind of each step is given ("known wind" evaluation)."""
        ctrl = seq[:, H - 1:-1, N_STATE:N_STATE + N_CTRL]            # control applied from k to k+1
        if hold_wind:
            wind = seq[:, H - 1:H, N_STATE + N_CTRL:N_FEAT].expand(-1, ctrl.shape[1], -1)
        else:
            wind = seq[:, H - 1:-1, N_STATE + N_CTRL:N_FEAT]
        return torch.cat([ctrl, wind], -1)

    def latents(self, seq, H, hold_wind=True, ac=None):
        """seq : (B, H+T, 16) -> z_0 (B, D), predicted latents z_1..z_T (B, T, D), future inputs (B, T, 7)."""
        U = self.future_inputs(seq, H, hold_wind)
        z0 = self.encode(seq[:, :H], ac)
        return z0, self.predictor.rollout(z0, self.predictor.inputs(seq, H, U)), U

    def predict_latents(self, seq, H, hold_wind=True, ac=None):
        """seq : (B, H+T, 16) -> predicted latents (B, T, D) for steps t+1..t+T."""
        return self.latents(seq, H, hold_wind, ac)[1]

    def head_states(self, z0, zs, U, seq, H, ac=None):
        """Normalized predicted states (B, T, 9) and, for the physics head, raw outputs of the correction."""
        if self.head == "mlp":
            return self.decoder(zs), None
        if self.head == "mlpu":                                       # z_{k+1} with the command applied from k
            return self.decoder(torch.cat([zs, U], -1)), None
        zk = torch.cat([z0[:, None], zs[:, :-1]], 1)                 # latent at the start of each step
        return self.decoder(zk, seq[:, H - 1, :N_STATE], U, ac)

    def predict_states(self, seq, H, hold_wind=True, ac=None):
        z0, zs, U = self.latents(seq, H, hold_wind, ac)
        return self.head_states(z0, zs, U, seq, H, ac)

    def target_latents(self, seq, H, ac=None, priv=None):
        """Encoder applied to the true state windows ending at t+1..t+T -> (B, T, D).
        With target_window Ht < H, each target window holds only the last Ht steps: a window of H steps shares
        H - k of them with the context, so a latent of the slow content of the past is already a good target.
        The causal encoder takes any window length (left zero padding, i.e. the normalized mean, before it).
        Asymmetric JEPA (target_encoder): the target encoder instead, with the normalized privileged parameters
        priv (B, n_priv) as its context."""
        Ht = min(self.target_window or H, H)
        win = seq[:, H - Ht + 1:, :N_STATE].unfold(1, Ht, 1)          # (B, T, 9, Ht), ending at t+1..t+T
        B, T = win.shape[:2]
        if self.target_encoder is None:   # each target window with the radar image of its own last step
            c = self.ctx(ac)
            env = None if self.env is None else self.env(seq[:, H:, N_FEAT:].reshape(B * T, -1))
            enc, c = self.encoder, _cat(None if c is None else c.repeat_interleave(T, 0), env)
        else:
            enc, c = self.target_encoder, None if priv is None else priv.repeat_interleave(T, 0)
        z = enc(win.reshape(B * T, N_STATE, Ht).transpose(1, 2), c)
        return z.reshape(B, T, -1)

    def true_latents(self, seq, H, ac=None):
        """Encoder (the context one, full H windows) applied to the true state windows ending at t..t+T
        -> (B, T + 1, D): the z_k of the inverse-dynamics loss."""
        win = seq[:, :, :N_STATE].unfold(1, H, 1)                     # (B, T + 1, 9, H), ending at t..t+T
        B, T1 = win.shape[:2]
        c = self.ctx(ac)
        env = None if self.env is None else self.env(seq[:, H - 1:, N_FEAT:].reshape(B * T1, -1))
        c = _cat(None if c is None else c.repeat_interleave(T1, 0), env)
        return self.encoder(win.reshape(B * T1, N_STATE, H).transpose(1, 2), c).reshape(B, T1, -1)

    def inverse_loss(self, seq, H, ac=None):
        """Inverse-dynamics loss: mean squared error of g(z_k, z_{k+1}, u_{k-1}) on the normalized command u_k
        (applied from k to k+1), k = t..t+T-1, with z_k from true_latents (true windows, not the predicted
        latents: the predictor receives u_k, reading it back from its output would teach nothing)."""
        z = self.true_latents(seq, H, ac)
        u = seq[:, H - 2:-1, N_STATE:N_STATE + N_CTRL]               # u_{t-1}..u_{t+T-1}
        return ((self.inverse(z[:, :-1], z[:, 1:], u[:, :-1]) - u[:, 1:]) ** 2).mean()

    def n_params(self):
        parts = [("encodeur", self.encoder), ("predicteur", self.predictor), ("decodeur", self.decoder)]
        if self.env is not None:
            parts.append(("encodeur_radar", self.env))
        if self.target_encoder is not None:                          # training only, not part of the flown model
            parts.append(("encodeur_cible", self.target_encoder))
        if self.inverse is not None:                                 # training only, not part of the flown model
            parts.append(("dynamique_inverse", self.inverse))
        return {k: sum(p.numel() for p in m.parameters()) for k, m in parts}


# architecture options of earlier studies, removed from this code (they are in the tag ultrastick-final):
# config.json key -> the value that means "off"; the last one only changes the physics head. A run that used one of
# them cannot be rebuilt here. (Training-only options, such as the EMA target encoder, do not matter for loading.)
# The residual head and the "param" correction were removed, then restored with the same layers.
REMOVED_OPTIONS = dict(action_history=0, context_dim=0, oracle_params=0)
KEPT_CORRECTIONS = ("free", "param")                                 # physics head; "porth" was removed
INV_HIDDEN = 32                     # hidden width of the inverse-dynamics network of the runs with lambda_inv > 0


def model_from_config(cfg, prior=None):
    """Rebuild the model of a run (config.json). v1 runs lack the v2 keys: v1 values are used, and runs older than
    an option lack its key: its default (off) is used."""
    physics = cfg.get("head") == "physics"
    keys = list(REMOVED_OPTIONS)[:2] + (list(REMOVED_OPTIONS)[2:] if physics else [])
    used = [f"{k}={cfg[k]}" for k in keys if cfg.get(k) not in (None, REMOVED_OPTIONS[k])]
    if physics and cfg.get("correction", "free") not in KEPT_CORRECTIONS:
        used.append(f"correction={cfg['correction']}")
    if used:
        raise ValueError(f"this run uses {', '.join(used)}, removed from this version of the code: "
                         f"check out the tag ultrastick-final to load it")
    if cfg.get("mode") == "mlp_direct":                              # plain MLP baseline, no latent
        from wingjepa.models.mlp_direct import MLPDirect
        return MLPDirect.from_config(cfg)
    from wingjepa.data.windows import Normalizer
    ints = lambda v, d: tuple(int(x) for x in str(v).split(",")) if v is not None else d
    return WorldModel(z_dim=cfg["z_dim"], tcn_channels=ints(cfg.get("channels"), (16, 16, 32)),
                      dilations=ints(cfg.get("dilations"), (1, 2, 4)),
                      n_ctx=5 if cfg.get("aircraft_input") else 0, head=cfg.get("head", "mlp"),
                      prior=prior or cfg.get("prior"), norm=Normalizer.from_dict(cfg["norm"]),
                      out_scale=cfg.get("out_scale", 0.1), n_sub=cfg.get("n_sub", 1),
                      act_channels=ints(cfg.get("act_channels"), None) if cfg.get("action_encoder") else None,
                      n_priv=int(cfg.get("n_priv") or 0) if cfg.get("target_priv") else 0,
                      predictor=cfg.get("predictor") or "gru", target_window=int(cfg.get("target_window") or 0),
                      correction=cfg.get("correction") or "free", param_bound=float(cfg.get("param_bound") or 0.0),
                      n_inv=INV_HIDDEN if float(cfg.get("lambda_inv") or 0) > 0 else 0,
                      ac_norm=cfg.get("ac_norm"), head_inputs=cfg.get("head_inputs") or "zsu",
                      n_env=int(cfg.get("n_env") or 0), env_dim=int(cfg.get("env_dim") or 16))
