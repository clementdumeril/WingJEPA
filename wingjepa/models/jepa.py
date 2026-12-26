"""Latent world model: TCN state encoder, recurrent predictor, interchangeable head.

  past states (B, H, 9)            --encoder-->    latent z_0 (B, D)
  z_k, commands and wind of step k --predictor-->  z_{k+1}
  latents                          --head-->       states (B, T, 9), normalized

The encoder reads the states only; the commands enter through the predictor, as in SkyJEPA (arXiv 2606.23444, eq. 7-8).
The wind estimate is held at its last measured value over the rollout.

Heads (WorldModel, argument head):
  mlp        state_{k+1} = MLP(z_{k+1})
  mlpu       state_{k+1} = MLP(z_{k+1}, commands and wind of step k)
  physics    learned aerodynamic coefficients + rigid-body equations (wingjepa/models/physics.py)
  residual   s_{k+1} = s_k + MLP(z_k, s_k, u_k): inputs of the physics head, no equations of motion (ResidualHead);
             with head_inputs="su" it is the state-command head, which does not read the latent

Used in training only: target encoder of the asymmetric JEPA (n_priv > 0), inverse-dynamics network (n_inv > 0).
model_from_config rebuilds the model of a run from its config.json (scripts/train_a.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from wingjepa.data.windows import N_CTRL, N_FEAT, N_STATE, N_WIND, Normalizer


class CausalBlock(nn.Module):
    """Dilated causal 1D convolution, GELU and residual connection."""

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
    """GRU over the latent. With act_channels, the commands go through an action encoder first (Enc_phi of SkyJEPA), a
    causal TCN: at each step the GRU receives the encoding of the command window ending at that step instead of the raw
    command. The action encoder belongs to the predictor: trained, frozen and reused with it."""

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
    a_k (n_a): action-encoder output of step k, or the raw normalized commands without action encoder; w_k (3): wind;
    f: MLP (z_dim + 3 -> f_hidden -> z_dim); B: MLP (z_dim -> b_hidden -> z_dim x n_a). The command reaches z_{k+1}
    linearly, through a gain read from the current latent, as in the control-affine form of flight dynamics.
    The last layers of f and B start at zero: the untrained predictor is z_{k+1} = z_k."""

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
    """Inverse-dynamics network (training only, --lambda-inv of scripts/train_a.py): normalized command u_k from the
    encoder latents z_k, z_{k+1} of the true state windows ending at k and k+1, and the previous command u_{k-1}.
    u_{k-1} already gives the persistent part of the command, so the latents have to hold its change, that is its effect
    on the state between k and k+1."""

    def __init__(self, z_dim=32, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * z_dim + N_CTRL, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, N_CTRL))

    def forward(self, z0, z1, u_prev):              # (B, ..., D), (B, ..., D), (B, ..., 4) -> (B, ..., 4)
        return self.net(torch.cat([z0, z1, u_prev], -1))


class ResidualHead(nn.Module):
    """The physics head without the equations of motion: same inputs (latent z_k, current state, commands and wind),
    same start from the measured state, same integration, with s_{k+1} = s_k + out_scale * MLP(z_k, s_k, u_k). It
    separates what the physics head gains from Newton-Euler and what it gains from reading (s_k, u_k).
    inputs: subset of z (latent), s (state), u (commands and wind); "su" is the state-command head."""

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
        U (B, T, 7): normalized future inputs -> predicted states (B, T, 9), raw outputs (B, T, 9)."""
        s, out, raws = s0, [], []
        for k in range(U.shape[1]):
            x = dict(z=zs[:, k], s=s, u=U[:, k])
            raw = self.net(torch.cat([x[c] for c in self.inputs], -1))
            s = s + self.out_scale * raw
            out.append(s)
            raws.append(raw)
        return torch.stack(out, 1), torch.stack(raws, 1)


class MLPDecoder(nn.Module):
    """Two-hidden-layer MLP from the latent (and the inputs, head "mlpu") to the 9 normalized states."""

    def __init__(self, z_dim=32, hidden=64, n_out=N_STATE):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, z):
        return self.net(z)


def sigreg(z, n_proj=256, n_knots=17, t_max=5.0):
    """SIGReg (LeJEPA, Balestriero and LeCun 2025, arXiv 2511.08544): pushes the latents z (N, D) of a batch towards an
    isotropic Gaussian. Epps-Pulley statistic on random projections: gap between the empirical characteristic function
    and that of N(0, 1), weighted by exp(-t^2/2)."""
    N, D = z.shape
    A = torch.randn(D, n_proj, device=z.device)
    A = A / A.norm(dim=0, keepdim=True)
    t = torch.linspace(-t_max, t_max, n_knots, device=z.device)
    w = torch.exp(-0.5 * t**2)
    x = (z @ A).unsqueeze(-1) * t                   # (N, M, K)
    ecf_re, ecf_im = torch.cos(x).mean(0), torch.sin(x).mean(0)   # (M, K)
    err = ((ecf_re - w) ** 2 + ecf_im**2) * w
    return torch.trapezoid(err, t, dim=-1).mean() * N


def set_aircraft_norm(module, ac_norm):
    """Normalization of the aircraft input of a model (WorldModel, MLPDirect): ac_norm = {"mean": [5], "std": [5]}, the
    statistics of the training flights stored in config.json by scripts/train_a.py; None for a model without aircraft
    input. The buffers stay outside the state dict: they are rebuilt from the config."""
    if module.n_ctx and ac_norm is None:
        raise ValueError("a model with the aircraft input needs ac_norm (config.json)")
    for k in ("mean", "std"):
        v = None if ac_norm is None else torch.tensor(ac_norm[k], dtype=torch.float32)
        module.register_buffer(f"ac_{k}", v, persistent=False)


def aircraft_input(module, ac):
    """Aircraft parameters (B, 5) -> standardized model input (B, 5), None for a model without aircraft input."""
    if not module.n_ctx:
        return None
    return (ac[:, :5] - module.ac_mean) / module.ac_std


class WorldModel(nn.Module):
    """Encoder, predictor and head.

    head: "mlp", "mlpu", "physics" (needs prior and norm) or "residual"; head_inputs: inputs of the residual head.
    correction, param_bound: kind of physics correction, "free" or "param" (wingjepa/models/physics.py).
    act_channels: channels of the action encoder; None: the predictor reads the raw commands.
    predictor: "gru" (GRUPredictor) or "affine" (AffinePredictor).
    n_ctx, ac_norm: 5 and its normalization when the encoder reads the mass and the inertias, else 0 and None.
    n_env, env_dim: size of the radar image and of its encoding (storm data), 0 without radar.
    target_window: length of the windows encoded as JEPA targets (0: H, the context length).
    n_priv > 0: asymmetric JEPA, a separate target encoder reads the clean future windows and n_priv simulator
    parameters (training only).
    n_inv > 0: inverse-dynamics network of that hidden width (training only)."""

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
        held at its last known value (in flight, the future wind is not known).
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
        """Normalized predicted states (B, T, 9) and raw outputs of the physics or residual head (None for the MLPs)."""
        if self.head == "mlp":
            return self.decoder(zs), None
        if self.head == "mlpu":                                       # z_{k+1} with the command applied from k
            return self.decoder(torch.cat([zs, U], -1)), None
        zk = torch.cat([z0[:, None], zs[:, :-1]], 1)                 # latent at the start of each step
        return self.decoder(zk, seq[:, H - 1, :N_STATE], U, ac)

    def predict_states(self, seq, H, hold_wind=True, ac=None):
        """seq: (B, H+T, 16 [+ radar]) normalized -> predicted normalized states (B, T, 9), raw head outputs or None."""
        z0, zs, U = self.latents(seq, H, hold_wind, ac)
        return self.head_states(z0, zs, U, seq, H, ac)

    def target_latents(self, seq, H, ac=None, priv=None):
        """JEPA targets: encoder applied to the true state windows ending at t+1..t+T -> (B, T, D).
        target_window Ht < H: each window holds the last Ht steps only, so that it shares fewer steps with the context.
        Asymmetric JEPA: the separate target encoder instead, with the normalized parameters priv (B, n_priv)."""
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
        """Encoder applied to the true state windows ending at t..t+T -> (B, T + 1, D), for the inverse dynamics."""
        win = seq[:, :, :N_STATE].unfold(1, H, 1)                     # (B, T + 1, 9, H), ending at t..t+T
        B, T1 = win.shape[:2]
        c = self.ctx(ac)
        env = None if self.env is None else self.env(seq[:, H - 1:, N_FEAT:].reshape(B * T1, -1))
        c = _cat(None if c is None else c.repeat_interleave(T1, 0), env)
        return self.encoder(win.reshape(B * T1, N_STATE, H).transpose(1, 2), c).reshape(B, T1, -1)

    def inverse_loss(self, seq, H, ac=None):
        """Mean squared error of the inverse dynamics on the normalized commands u_k, k = t..t+T-1. Latents of the true
        windows, not the predicted ones: the predictor receives u_k, so reading it back would teach nothing."""
        z = self.true_latents(seq, H, ac)
        u = seq[:, H - 2:-1, N_STATE:N_STATE + N_CTRL]               # u_{t-1}..u_{t+T-1}
        return ((self.inverse(z[:, :-1], z[:, 1:], u[:, :-1]) - u[:, 1:]) ** 2).mean()

    def n_params(self):
        """Number of parameters of each part."""
        parts = [("encoder", self.encoder), ("predictor", self.predictor), ("head", self.decoder)]
        if self.env is not None:
            parts.append(("radar_encoder", self.env))
        if self.target_encoder is not None:                          # training only, not part of the flown model
            parts.append(("target_encoder", self.target_encoder))
        if self.inverse is not None:                                 # training only, not part of the flown model
            parts.append(("inverse_dynamics", self.inverse))
        return {k: sum(p.numel() for p in m.parameters()) for k, m in parts}


# architecture options that this version no longer has (config.json key -> "off" value): a run that used one of them is
# refused instead of being rebuilt with the wrong network. oracle_params only concerns the physics head.
REMOVED_OPTIONS = dict(action_history=0, context_dim=0, oracle_params=0)
CORRECTIONS = ("free", "param")     # physics head
INV_HIDDEN = 32                     # hidden width of the inverse-dynamics network (--lambda-inv)


def _ints(v, default):
    """"8,8,16" -> (8, 8, 16)."""
    return tuple(int(x) for x in str(v).split(",")) if v is not None else default


def model_from_config(cfg, prior=None):
    """Rebuild the model of a run from its config.json. An option missing from the config is off."""
    physics = cfg.get("head") == "physics"
    keys = [k for k in REMOVED_OPTIONS if physics or k != "oracle_params"]
    used = [f"{k}={cfg[k]}" for k in keys if cfg.get(k) not in (None, REMOVED_OPTIONS[k])]
    if physics and cfg.get("correction", "free") not in CORRECTIONS:
        used.append(f"correction={cfg['correction']}")
    if used:
        raise ValueError(f"this run uses {', '.join(used)}, removed from this version of the code")
    if cfg.get("mode") == "mlp_direct":                              # MLP on the state, no latent
        from wingjepa.models.mlp_direct import MLPDirect
        return MLPDirect.from_config(cfg)
    return WorldModel(z_dim=cfg["z_dim"], tcn_channels=_ints(cfg.get("channels"), (16, 16, 32)),
                      dilations=_ints(cfg.get("dilations"), (1, 2, 4)),
                      n_ctx=5 if cfg.get("aircraft_input") else 0, head=cfg.get("head", "mlp"),
                      prior=prior or cfg.get("prior"), norm=Normalizer.from_dict(cfg["norm"]),
                      out_scale=cfg.get("out_scale", 0.1), n_sub=cfg.get("n_sub", 1),
                      act_channels=_ints(cfg.get("act_channels"), None) if cfg.get("action_encoder") else None,
                      n_priv=int(cfg.get("n_priv") or 0) if cfg.get("target_priv") else 0,
                      predictor=cfg.get("predictor") or "gru", target_window=int(cfg.get("target_window") or 0),
                      correction=cfg.get("correction") or "free", param_bound=float(cfg.get("param_bound") or 0.0),
                      n_inv=INV_HIDDEN if float(cfg.get("lambda_inv") or 0) > 0 else 0,
                      ac_norm=cfg.get("ac_norm"), head_inputs=cfg.get("head_inputs") or "zsu",
                      n_env=int(cfg.get("n_env") or 0), env_dim=int(cfg.get("env_dim") or 16))
