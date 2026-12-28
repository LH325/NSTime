import math

import torch
import torch.nn as nn
import torch.nn.functional as F



class RecurrentCyclePlus(nn.Module):
    def __init__(
        self,
        cycle_len: int,
        channel_size: int,
        rank: int | None = None,
        smooth_kernel: int = 5,
        smooth_iters: int = 1,
        learnable_phase: bool = True,
        init_scale: float = 0.01,
    ):
        super().__init__()
        self.L = int(cycle_len)
        self.C = int(channel_size)
        self.rank = int(rank) if rank is not None else None

        if self.rank is None:
            self.data = nn.Parameter(init_scale * torch.randn(self.L, self.C))
            self.U = None
            self.V = None
        else:
            self.U = nn.Parameter(init_scale * torch.randn(self.L, self.rank))
            self.V = nn.Parameter(init_scale * torch.randn(self.rank, self.C))
            self.data = None

        self.smooth_kernel = int(smooth_kernel)
        self.smooth_iters = int(smooth_iters)

        if self.smooth_kernel > 1:
            assert self.smooth_kernel % 2 == 1, "smooth_kernel must be odd"
            w = torch.ones(
                1, 1, self.smooth_kernel, dtype=torch.float32
            ) / float(self.smooth_kernel)
            self.register_buffer("_smooth_w", w, persistent=False)
        else:
            self.register_buffer("_smooth_w", torch.empty(0), persistent=False)

        if learnable_phase:
            self.phase = nn.Parameter(torch.zeros(self.C))
        else:
            self.register_buffer("phase", torch.zeros(self.C), persistent=False)

    def _get_table(self) -> torch.Tensor:
        if self.rank is None:
            table = self.data
        else:
            table = self.U @ self.V
        return table

    def _circular_smooth(self, table: torch.Tensor) -> torch.Tensor:
        if self.smooth_kernel <= 1 or self.smooth_iters <= 0:
            return table

        x = table.transpose(0, 1).unsqueeze(0)  # [1, C, L]
        pad = (self.smooth_kernel - 1) // 2

        for _ in range(self.smooth_iters):
            x_pad = torch.cat([x[..., -pad:], x, x[..., :pad]], dim=-1)
            w = self._smooth_w.to(device=x.device, dtype=x.dtype).repeat(
                self.C, 1, 1
            )
            x = F.conv1d(x_pad, w, groups=self.C)

        return x.squeeze(0).transpose(0, 1).contiguous()

    def forward(self, index: torch.Tensor, length: int) -> torch.Tensor:
        if index.dim() != 1:
            index = index.view(-1)

        B = index.shape[0]
        device = index.device

        table = self._get_table()
        table = self._circular_smooth(table)

        coord_dtype = torch.promote_types(table.dtype, torch.float32)
        offsets = torch.arange(length, device=device, dtype=coord_dtype)
        t = index.to(dtype=coord_dtype)[:, None] + offsets[None, :]

        phase = self.phase.to(device=device, dtype=coord_dtype)
        t_c = t[..., None] + phase.view(1, 1, self.C)

        t0 = torch.floor(t_c)
        alpha = (t_c - t0).clamp(0, 1)
        t0 = t0.to(torch.long)
        t1 = t0 + 1

        t0 = torch.remainder(t0, self.L)
        t1 = torch.remainder(t1, self.L)

        c_idx = (
            torch.arange(self.C, device=device)
            .view(1, 1, self.C)
            .expand(B, length, self.C)
        )

        v0 = table[t0, c_idx]
        v1 = table[t1, c_idx]
        out = (1 - alpha) * v0 + alpha * v1
        return out.to(dtype=table.dtype).contiguous()


class MovingAverage(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd!"
        self.avg_pool = nn.AvgPool1d(
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size - 1) // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_perm = x.permute(0, 2, 1)
        trend = self.avg_pool(x_perm).permute(0, 2, 1)
        return trend


class StrictMultiScaleDecomp(nn.Module):
    def __init__(self, kernel_size: int, levels: int = 3):
        super().__init__()
        self.ma = MovingAverage(kernel_size)
        self.levels = int(levels)

    def forward(self, x: torch.Tensor):
        T = x
        details = []

        for _ in range(self.levels):
            T_next = self.ma(T)
            D = T - T_next
            details.append(D)
            T = T_next

        base = T
        return details, base


ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh, "gelu": nn.GELU}


class DetailMLP_A(nn.Module):
    """Map the history dimension of [B, C, seq_len] to pred_len."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()
        self.fc1 = nn.Linear(seq_len, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.act = ACTIVATIONS[activation]()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc1(x)
        z = self.ln(z)
        z = self.act(z)
        z = self.drop(z)
        y = self.fc2(z)
        return y


class HighFreqAmpPhase(nn.Module):
    def __init__(
        self,
        cycle_len: int,
        channel_size: int,
        rank: int = 16,
        omega_mul: float = 1.0,
        smooth_kernel: int = 1,
        smooth_iters: int = 0,
        learnable_phase: bool = True,
        init_scale: float = 0.01,
        variant: str = "full",
        fixed_amplitude: float = math.log(2.0),
    ):
        super().__init__()

        self.variant = variant
        self.fixed_amplitude = float(fixed_amplitude)
        if not math.isfinite(self.fixed_amplitude) or self.fixed_amplitude <= 0:
            raise ValueError("The fixed amplitude must be finite and positive.")
        self.L = int(cycle_len)
        self.C = int(channel_size)

        self.amp = RecurrentCyclePlus(
            cycle_len=self.L,
            channel_size=self.C,
            rank=rank,
            smooth_kernel=smooth_kernel,
            smooth_iters=smooth_iters,
            learnable_phase=learnable_phase,
            init_scale=init_scale,
        )
        self.phi = RecurrentCyclePlus(
            cycle_len=self.L,
            channel_size=self.C,
            rank=rank,
            smooth_kernel=smooth_kernel,
            smooth_iters=smooth_iters,
            learnable_phase=learnable_phase,
            init_scale=init_scale,
        )

        # Keep parameter names and initialization order the same.
        if self.variant == "no_amp":
            self.amp.requires_grad_(False)
        elif self.variant == "no_phase":
            self.phi.requires_grad_(False)

        omega0 = 2.0 * math.pi / float(self.L)
        self.register_buffer(
            "omega",
            torch.tensor(float(omega_mul * omega0)),
            persistent=False,
        )

    def forward(self, index: torch.Tensor, length: int) -> torch.Tensor:
        if index.dim() != 1:
            index = index.view(-1)

        if self.variant == "direct_waveform":
            first_waveform = self.amp(index, length)
            second_waveform = self.phi(index, length)
            return (first_waveform + second_waveform).contiguous()

        device = index.device
        if self.variant == "no_amp":
            P = self.phi(index, length)
            A = torch.full_like(P, self.fixed_amplitude)
        else:
            A = F.softplus(self.amp(index, length))
            if self.variant == "no_phase":
                P = torch.zeros_like(A)
            else:
                P = self.phi(index, length)

        # Preserve the fractional carrier frequency and time coordinates.
        coord_dtype = torch.promote_types(A.dtype, torch.float32)
        offsets = torch.arange(length, device=device, dtype=coord_dtype)
        t = (
            index.to(dtype=coord_dtype)[:, None] + offsets[None, :]
        ).unsqueeze(-1)

        omega = self.omega.to(device=device, dtype=coord_dtype)
        theta = omega * t + P
        return (A * torch.cos(theta)).to(dtype=A.dtype).contiguous()


class MixerMLP(nn.Module):
    """Mix channels inside the hidden state of the temporal MLP."""
    def __init__(self, seq_len, hidden, pred_len, channels, act, dropout):
        super().__init__()
        self.fc1 = nn.Linear(seq_len, hidden)
        self.act = ACTIVATIONS[act]()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, pred_len)
        self.mix = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.mix.weight)

    def forward(self, x):
        h = self.fc1(x)
        context = self.mix(h.transpose(1, 2)).transpose(1, 2)
        h = h + context / math.sqrt(self.mix.in_features)
        return self.fc2(self.drop(self.act(h)))


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.model_type = configs.model_type
        self.d_model = configs.d_model
        self.use_revin = configs.use_revin
        self.hidden = configs.hidden
        self.ddropout = configs.detail_dropout
        self.mdropout = configs.main_dropout
        self.crank = configs.cycle_rank
        self.ckernel = configs.cycle_kernel
        self.hrank = configs.high_rank
        self.hkernel = configs.high_kernel
        mechanism_variant = getattr(configs, "mechanism_variant", None) or "full"
        fixed_amplitude = getattr(configs, "mechanism_fixed_amplitude", math.log(2.0))

        self.cycleQueue = RecurrentCyclePlus(
            cycle_len=self.cycle_len,
            channel_size=self.enc_in,
            rank=self.crank,
            smooth_kernel=self.ckernel,
            smooth_iters=2,
            learnable_phase=True,
        )

        self.w = nn.Parameter(0.02 * torch.randn(1, self.enc_in))

        # PEMS recipes use the suffix only for the three detail MLPs.
        head = getattr(configs, "head", "shallow")
        plain_details = head.endswith("_plain")
        head = head.removesuffix("_plain")
        self.modelr = nn.ModuleList([
            DetailMLP_A(
                self.seq_len,
                self.pred_len,
                self.d_model,
                dropout=self.ddropout,
                activation=getattr(configs, "detail_act", "relu"),
            )
            for _ in range(3)
        ])

        if plain_details:
            for mlp in self.modelr:
                mlp.ln = nn.Identity()

        self.detail_scale = nn.Parameter(torch.zeros(3, 1, 1))

        omega_muls = [1.0, 2.0, 4.0]
        self.detail_hf = nn.ModuleList([
            HighFreqAmpPhase(
                cycle_len=self.cycle_len,
                channel_size=self.enc_in,
                rank=self.hrank,
                omega_mul=omega_muls[j],
                smooth_kernel=self.hkernel,
                smooth_iters=0,
                learnable_phase=True,
                init_scale=0.01,
                variant=mechanism_variant,
                fixed_amplitude=fixed_amplitude,
            )
            for j in range(3)
        ])

        self.hf_gate = nn.Parameter(
            -4.0 * torch.ones(3, 1, self.enc_in)
        )

        assert self.model_type in ["linear", "mlp"]
        if self.model_type == "linear":
            self.model = nn.Linear(self.seq_len, self.pred_len)
        elif head == "mixer":
            self.model = MixerMLP(
                self.seq_len, self.hidden, self.pred_len, self.enc_in,
                configs.main_act1, self.mdropout,
            )
        elif head == "deep":
            self.model = nn.Sequential(
                nn.Linear(self.seq_len, self.hidden),
                ACTIVATIONS[configs.main_act1](),
                nn.Linear(self.hidden, self.hidden),
                ACTIVATIONS[configs.main_act2 or "relu"](),
                nn.Dropout(self.mdropout),
                nn.Linear(self.hidden, self.pred_len),
            )
        elif head == "shallow":
            self.model = nn.Sequential(
                nn.Linear(self.seq_len, self.hidden),
                ACTIVATIONS[getattr(configs, "main_act1", "relu")](),
                nn.Linear(self.hidden, self.pred_len),
            )
        else:
            raise ValueError(configs.head)

        self.decom = StrictMultiScaleDecomp(kernel_size=3, levels=3)
        self.act = nn.Tanh()

    def forward(
        self,
        x: torch.Tensor,
        cycle_index: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        # The data loader returns the cycle index at the first forecast step.
        forecast_cycle_index = cycle_index.remainder(self.cycle_len)
        history_cycle_index = (
            forecast_cycle_index - self.seq_len
        ).remainder(self.cycle_len)

        details, base = self.decom(x)

        x_main = base - self.cycleQueue(history_cycle_index, self.seq_len)
        y = self.model(x_main.permute(0, 2, 1)).permute(0, 2, 1)
        y = y + self.cycleQueue(forecast_cycle_index, self.pred_len)

        for j, Dj in enumerate(details):
            hf_in = self.detail_hf[j](history_cycle_index, self.seq_len)
            hf_out = self.detail_hf[j](forecast_cycle_index, self.pred_len)

            gate = torch.sigmoid(self.hf_gate[j]).view(1, 1, self.enc_in)
            Dj_res = Dj - gate * hf_in

            pred = self.modelr[j](Dj_res.permute(0, 2, 1))
            out = pred.permute(0, 2, 1)

            scale = self.act(self.detail_scale[j])
            y = y + scale * out + gate * hf_out

        y = y + self.w

        if self.use_revin:
            y = y * torch.sqrt(seq_var) + seq_mean

        return y
