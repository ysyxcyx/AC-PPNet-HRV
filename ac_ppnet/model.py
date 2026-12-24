"""AC-PPNet strictly causal multiscale backbone and modular circular-manifold heads.

All modules satisfy strict causal prefix invariance under a fixed lookahead budget M:
    F(X_{1:n+M})_n == F(X_{1:T})_n   for all n <= T - M.

When all innovation heads are disabled (use_phys_head=False, use_harm2_head=False,
use_vm_head=False), CausalSpatialPhasorUNetV2 matches the deterministic baseline (Det-Base)
backbone parameter-for-parameter. Enabling Aux + Harm + Prec adds only +147 inference parameters
(+0.03%) per backbone because the Aux physiological auxiliary head is discarded at test time.
"""

from numbers import Integral
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


UNET_ARCHITECTURES = ("causal_unet_mimo33", "causal_unet_joint57", "causal_unet_film57")
MIMO_ARCHITECTURES = ("causal_unet_mimo33",)
FILM_ARCHITECTURES = ("causal_unet_film57",)
LOOKAHEAD_BUDGETS = (0, 30, 50, 100, 150)


class CausalDynamicSpatialSE1D(nn.Module):
    """Causal trailing-energy Squeeze-and-Excitation input gating layer."""

    def __init__(self, channels: int, win: int = 65, *, conv=nn.Conv1d):
        super().__init__()
        self.win = int(win)
        mid = max(8, channels // 4)
        self.gate = nn.Sequential(
            conv(channels, mid, 1),
            nn.GELU(),
            conv(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        energy = F.avg_pool1d(F.pad(x * x, (self.win - 1, 0)), self.win, stride=1)
        return x * (0.5 + self.gate(torch.sqrt(energy + 1e-6)))


class RespFiLM1D(nn.Module):
    """Zero-initialized bounded respiratory FiLM modulation layer."""

    def __init__(self, channels: int, cond_ch: int = 6, *, conv=nn.Conv1d):
        super().__init__()
        mid = max(16, min(32, channels))
        self.fc1 = conv(cond_ch, mid, 1)
        self.fc2 = conv(mid, 2 * channels, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gain, bias = self.fc2(F.gelu(self.fc1(cond))).chunk(2, dim=1)
        return h * (1.0 + 0.5 * gain.tanh()) + 0.5 * bias.tanh()


class CausalGroupNorm1D(nn.Module):
    """Strictly causal trailing-window Group Normalization computed in FP64."""

    def __init__(self, num_groups: int = 4, channels: Optional[int] = None, win_frames: int = 1000):
        super().__init__()
        self.num_groups = int(num_groups)
        self.win_frames = int(win_frames)
        self.weight = nn.Parameter(torch.ones(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, frames = x.shape
        group = x.reshape(batch, self.num_groups, channels // self.num_groups, frames).to(torch.float64)
        group = group - group[..., :1].mean(dim=2, keepdim=True)
        moments = torch.stack((group.mean(dim=2), group.square().mean(dim=2)))
        prefix = moments.cumsum(dim=-1)
        if frames > self.win_frames:
            prefix = prefix - F.pad(prefix[..., :-self.win_frames], (self.win_frames, 0))
        counts = torch.arange(1, frames + 1, dtype=torch.float64, device=x.device).clamp_max(self.win_frames)
        mean, second = (prefix / counts).unbind(dim=0)
        var = (second - mean.square()).clamp_min(1e-5)
        h = (group - mean.unsqueeze(2)) * torch.rsqrt(var.unsqueeze(2) + 1e-5)
        return h.reshape_as(x).to(x.dtype) * self.weight + self.bias


class Fp32CausalGroupNorm1D(CausalGroupNorm1D):
    """Memory-bounded blockwise FP32 causal Group Normalization for long 1-RX streams."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, frames = x.shape
        win = self.win_frames
        group = x.reshape(batch, self.num_groups, channels // self.num_groups, frames)
        group = group - group[..., :1].mean(dim=2, keepdim=True)
        moments = torch.stack((group.mean(dim=2), group.square().mean(dim=2)))
        padded = F.pad(moments, (win, (-frames) % win))
        blocks = padded.unfold(-1, 2 * win, win)
        prefix = blocks.cumsum(dim=-1)
        sums = (prefix[..., win:] - prefix[..., :win]).flatten(-2)[..., :frames]
        counts = torch.arange(1, frames + 1, dtype=x.dtype, device=x.device).clamp_max(win)
        mean, second = (sums / counts).unbind(0)
        var = (second - mean.square()).clamp_min(1e-5)
        h = (group - mean.unsqueeze(2)) * torch.rsqrt(var.unsqueeze(2) + 1e-5)
        return h.reshape_as(x) * self.weight + self.bias


class _TiledConv1d(nn.Conv1d):
    """Cache-friendly tiled CPU evaluation preserving bit-exact causal conv outputs."""

    tile_frames = 32

    def _conv_forward(self, x, weight, bias):
        if x.device.type != "cpu" or self.training:
            return super()._conv_forward(x, weight, bias)
        batch, channels, frames = x.shape
        stride, dilation = self.stride[0], self.dilation[0]
        span = (self.kernel_size[0] - 1) * dilation + 1
        count = (frames - span) // stride + 1
        blocks = (count + self.tile_frames - 1) // self.tile_frames
        padded = F.pad(x, (0, (blocks * self.tile_frames - count) * stride))
        width = (self.tile_frames - 1) * stride + span
        windows = padded.unfold(-1, width, self.tile_frames * stride).transpose(1, 2)
        windows = windows.reshape(batch * blocks, channels, width).contiguous()
        output = F.conv1d(windows, weight, bias, stride=stride, dilation=dilation, groups=self.groups)
        output = output.reshape(batch, blocks, self.out_channels, self.tile_frames).transpose(1, 2)
        return output.reshape(batch, self.out_channels, -1)[..., :count].contiguous()


class CausalConv1d(_TiledConv1d):
    """Left-padded strictly causal 1-D convolution."""

    def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int = 1, *, bias: bool = True, groups: int = 1):
        super().__init__(in_ch, out_ch, k, dilation=dilation, bias=bias, groups=groups)
        self.left_pad = (k - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (self.left_pad, 0)))


class CausalGNResBlock1D(nn.Module):
    """Causal residual block with trailing-window Group Normalization and GELU."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 7, dilation: int = 1, win_frames: int = 1000, dropout: float = 0.0):
        super().__init__()
        groups = 4 if out_ch % 4 == 0 else 2 if out_ch % 2 == 0 else 1
        self.conv1 = CausalConv1d(in_ch, out_ch, k, dilation, bias=False)
        self.gn1 = CausalGroupNorm1D(groups, out_ch, win_frames)
        self.conv2 = CausalConv1d(out_ch, out_ch, k, dilation, bias=False)
        self.gn2 = CausalGroupNorm1D(groups, out_ch, win_frames)
        self.drop = nn.Dropout(dropout)
        self.skip = _TiledConv1d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.gn1(self.conv1(x))))
        return F.gelu(self.gn2(self.conv2(h)) + self.skip(x))


class CausalDown1D(_TiledConv1d):
    """Strictly causal stride-2 downsampling."""

    def __init__(self, channels: int):
        super().__init__(channels, channels, kernel_size=4, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (3, 0)))


class CausalUp1D(nn.Module):
    """Strictly causal repeat-interleave upsampling with depthwise smoothing."""

    def __init__(self, channels: int):
        super().__init__()
        self.smooth = CausalConv1d(channels, channels, 3, groups=channels)
        with torch.no_grad():
            self.smooth.weight.copy_(
                self.smooth.weight.new_tensor([0.25, 0.50, 0.25]).expand_as(self.smooth.weight)
            )
            self.smooth.bias.zero_()

    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        return self.smooth(x.repeat_interleave(2, dim=-1)[..., :target_len])


class CausalSpatialPhasorUNetV2(nn.Module):
    """AC-PPNet: Causal multiscale U-Net with asymmetric, harmonic, and Von Mises heads.

    Heads:
      - phasor_head (2 ch): primary uniform fundamental phasor p^{(1)} = (u, v) on S^1
      - omega_head (1 ch): instantaneous angular step in [0.025, 0.235] rad/frame
      - phys_head (2 ch, optional Aux): systolic-diastolic physiological phasor (training-only)
      - harm2_head (2 ch, optional Harm): 2nd-harmonic phasor e^{j 2 theta} (+98 params)
      - kappa_head (1 ch, optional Prec): von Mises concentration kappa_n in [0.1, 50.0] (+49 params)
    """

    def __init__(
        self,
        arch: str = "causal_unet_film57",
        lookahead_frames: int = 50,
        base: int = 16,
        in_ch: Optional[int] = None,
        *,
        use_phys_head: bool = True,
        use_harm2_head: bool = True,
        use_vm_head: bool = True,
        cond_ch: int = 6,
    ):
        super().__init__()
        if arch not in UNET_ARCHITECTURES:
            raise ValueError("Unknown architecture %r; expected one of %s" % (arch, UNET_ARCHITECTURES))
        default_in = 33 if arch in MIMO_ARCHITECTURES else 57
        self.in_ch = default_in if in_ch is None else int(in_ch)
        if not isinstance(base, Integral) or base < 1:
            raise ValueError("base must be a positive integer")
        if not isinstance(lookahead_frames, Integral) or lookahead_frames not in LOOKAHEAD_BUDGETS:
            raise ValueError("lookahead_frames must be one of %s" % (LOOKAHEAD_BUDGETS,))

        self.arch = arch
        self.lookahead_frames = int(lookahead_frames)
        self.base = int(base)
        self.cond_ch = int(cond_ch)
        self.use_film = arch in FILM_ARCHITECTURES
        self.use_phys_head = bool(use_phys_head)
        self.use_harm2_head = bool(use_harm2_head)
        self.use_vm_head = bool(use_vm_head)

        c1, c2, c3, c4 = base, 2 * base, 3 * base, 4 * base
        self.se_in = CausalDynamicSpatialSE1D(self.in_ch, win=65, conv=_TiledConv1d)

        def block(cin, cout, k, dilation, window, dropout=0.0):
            return CausalGNResBlock1D(cin, cout, k, dilation, window, dropout)

        self.enc1 = nn.Sequential(block(self.in_ch, c1, 9, 1, 1000), block(c1, c1, 7, 2, 1000))
        self.down1 = CausalDown1D(c1)
        self.enc2 = nn.Sequential(block(c1, c2, 7, 1, 500), block(c2, c2, 7, 2, 500))
        self.down2 = CausalDown1D(c2)
        self.enc3 = nn.Sequential(block(c2, c3, 7, 1, 250), block(c3, c3, 5, 2, 250))
        self.down3 = CausalDown1D(c3)
        self.enc4 = nn.Sequential(block(c3, c4, 7, 1, 125), block(c4, c4, 5, 2, 125))
        self.down4 = CausalDown1D(c4)
        self.bot = nn.Sequential(block(c4, c4, 7, 2, 63, 0.15), block(c4, c4, 7, 4, 63, 0.15))
        self.up4 = CausalUp1D(c4)
        self.dec4 = block(2 * c4, c3, 5, 1, 125)
        self.up3 = CausalUp1D(c3)
        self.dec3 = block(2 * c3, c2, 5, 1, 250)
        self.up2 = CausalUp1D(c2)
        self.dec2 = block(2 * c2, c1, 7, 1, 500)
        self.up1 = CausalUp1D(c1)
        self.dec1 = nn.Sequential(block(2 * c1, c1, 7, 1, 1000), block(c1, c1, 5, 1, 1000))

        if self.use_film:
            self.film = nn.ModuleDict({
                name: RespFiLM1D(channels, cond_ch=self.cond_ch, conv=_TiledConv1d)
                for name, channels in (
                    ("enc1", c1), ("enc2", c2), ("enc3", c3), ("enc4", c4), ("bot", c4),
                    ("dec4", c3), ("dec3", c2), ("dec2", c1), ("dec1", c1),
                )
            })

        self.phasor_head = CausalConv1d(c1, 2, 3)
        self.omega_head = CausalConv1d(c1, 1, 3)

        if self.use_phys_head:
            self.phys_head = CausalConv1d(c1, 2, 3)
        if self.use_harm2_head:
            self.harm2_head = CausalConv1d(c1, 2, 3)
        if self.use_vm_head:
            self.kappa_head = CausalConv1d(c1, 1, 3)
            nn.init.zeros_(self.kappa_head.weight)
            nn.init.constant_(self.kappa_head.bias, 1.85)

    @staticmethod
    def _shift(tensor: torch.Tensor, shift: int) -> torch.Tensor:
        if shift:
            return F.pad(tensor[..., shift:], (0, shift))
        return tensor

    def drop_training_only_heads(self) -> None:
        """Discard training-only Aux physiological auxiliary head before edge deployment."""
        if hasattr(self, "phys_head"):
            delattr(self, "phys_head")
        self.use_phys_head = False

    def forward_features(
        self, x: torch.Tensor, resp_torus: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, int]:
        if x.ndim != 3 or x.shape[1] != self.in_ch or x.shape[-1] == 0:
            raise ValueError("Expected nonempty input of shape (B, %d, T)" % self.in_ch)
        if self.use_film and (resp_torus is None or resp_torus.shape != (x.shape[0], self.cond_ch, x.shape[2])):
            raise ValueError("FiLM requires aligned respiratory torus of shape (B, %d, T)" % self.cond_ch)
        frames = x.shape[-1]
        if x.device.type == "cpu" and not self.training:
            right = (-frames) % (16 * _TiledConv1d.tile_frames)
            if right:
                x = F.pad(x, (0, right))
                if self.use_film:
                    resp_torus = F.pad(resp_torus, (0, right))
        if self.use_film:
            conditions = tuple(resp_torus[..., ::stride] for stride in (1, 2, 4, 8, 16))

        def mod(name, h, scale):
            return self.film[name](h, conditions[scale]) if self.use_film else h

        e1 = mod("enc1", self.enc1(self.se_in(x)), 0)
        e2 = mod("enc2", self.enc2(self.down1(e1)), 1)
        e3 = mod("enc3", self.enc3(self.down2(e2)), 2)
        e4 = mod("enc4", self.enc4(self.down3(e3)), 3)
        b = mod("bot", self.bot(self.down4(e4)), 4)
        d4 = mod("dec4", self.dec4(torch.cat((self.up4(b, e4.shape[-1]), e4), dim=1)), 3)
        d3 = mod("dec3", self.dec3(torch.cat((self.up3(d4, e3.shape[-1]), e3), dim=1)), 2)
        d2 = mod("dec2", self.dec2(torch.cat((self.up2(d3, e2.shape[-1]), e2), dim=1)), 1)
        d1 = mod("dec1", self.dec1(torch.cat((self.up1(d2, e1.shape[-1]), e1), dim=1)), 0)
        return d1, frames

    def forward_dict(
        self, x: torch.Tensor, resp_torus: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        d1, frames = self.forward_features(x, resp_torus)
        shift = min(self.lookahead_frames, frames)

        uv = self._shift(self.phasor_head(d1)[..., :frames], shift)
        omega = self._shift(0.025 + 0.21 * self.omega_head(d1).squeeze(1)[..., :frames].sigmoid(), shift)
        out = {"uv": uv, "omega": omega}

        if self.use_phys_head and hasattr(self, "phys_head"):
            out["uv_phys"] = self._shift(self.phys_head(d1)[..., :frames], shift)
        if self.use_harm2_head:
            out["uv_harm2"] = self._shift(self.harm2_head(d1)[..., :frames], shift)
        if self.use_vm_head:
            raw_k = self.kappa_head(d1).squeeze(1)[..., :frames]
            kappa = F.softplus(raw_k).clamp(min=0.1, max=50.0)
            out["kappa"] = self._shift(kappa, shift)
        return out

    def forward(
        self, x: torch.Tensor, resp_torus: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_dict(x, resp_torus)
        return out["uv"], out["omega"]


class Native1RXACPPNet(CausalSpatialPhasorUNetV2):
    """Single-channel (1-RX) AC-PPNet variant for 24-GHz CW interferometry (e.g., Schellenberger)."""

    def __init__(
        self,
        arch: str = "causal_unet_film",
        in_ch: int = 18,
        base: int = 16,
        lookahead_frames: int = 50,
        *,
        use_phys_head: bool = True,
        use_harm2_head: bool = True,
        use_vm_head: bool = True,
    ):
        mapped = arch if arch in UNET_ARCHITECTURES else (arch + "57")
        super().__init__(
            mapped,
            lookahead_frames=lookahead_frames,
            base=base,
            in_ch=in_ch,
            use_phys_head=use_phys_head,
            use_harm2_head=use_harm2_head,
            use_vm_head=use_vm_head,
        )
        self.arch = arch
        for parent in tuple(self.modules()):
            for name, child in tuple(parent.named_children()):
                if isinstance(child, CausalGroupNorm1D):
                    setattr(
                        parent,
                        name,
                        Fp32CausalGroupNorm1D(child.num_groups, child.weight.shape[1], child.win_frames),
                    )


# Convenient canonical alias
ACPPNet = CausalSpatialPhasorUNetV2


def count_inference_params(
    model: CausalSpatialPhasorUNetV2,
    *,
    need_harm2: Optional[bool] = None,
    need_vm: Optional[bool] = None,
) -> int:
    """Count exact test-time parameters (excluding training-only Aux phys_head)."""
    use_h2 = model.use_harm2_head if need_harm2 is None else bool(need_harm2)
    use_vm = model.use_vm_head if need_vm is None else bool(need_vm)
    total = 0
    for name, p in model.named_parameters():
        if name.startswith("phys_head."):
            continue
        if not use_h2 and name.startswith("harm2_head."):
            continue
        if not use_vm and name.startswith("kappa_head."):
            continue
        total += p.numel()
    return int(total)
