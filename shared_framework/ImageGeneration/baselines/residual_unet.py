"""Shape-native residual baseline for complex STFT restoration."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeparableResidualBlock(nn.Module):
    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        hidden_channels = channels * expansion
        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.expand = nn.Conv2d(channels, hidden_channels, kernel_size=1)
        self.project = nn.Conv2d(hidden_channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.depthwise(x)
        x = self.expand(x)
        x = F.gelu(x)
        x = self.project(x)
        return residual + x


class ResidualSpectrogramUNet(nn.Module):
    """Small U-Net that preserves arbitrary STFT height/width via pad/crop."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        base_channels: int = 32,
        add_input_residual: bool = True,
    ) -> None:
        super().__init__()
        self.pad_multiple = 4
        self.add_input_residual = add_input_residual
        self.stem = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.enc0 = SeparableResidualBlock(base_channels)
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.enc1 = SeparableResidualBlock(base_channels * 2)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1)
        self.mid = nn.Sequential(
            SeparableResidualBlock(base_channels * 4),
            SeparableResidualBlock(base_channels * 4),
        )

        self.up1 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec1_reduce = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=1)
        self.dec1 = SeparableResidualBlock(base_channels * 2)
        self.up0 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec0_reduce = nn.Conv2d(base_channels * 2, base_channels, kernel_size=1)
        self.dec0 = SeparableResidualBlock(base_channels)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def _pad(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        height, width = x.shape[-2:]
        pad_h = (self.pad_multiple - height % self.pad_multiple) % self.pad_multiple
        pad_w = (self.pad_multiple - width % self.pad_multiple) % self.pad_multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, (height, width)

    @staticmethod
    def _crop(x: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        height, width = shape
        return x[..., :height, :width]

    def forward_with_features(self, interf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, original_shape = self._pad(interf)
        x0 = self.enc0(self.stem(x))
        x1 = self.enc1(self.down1(x0))
        x2 = self.mid(self.down2(x1))

        y1 = self.up1(x2)
        y1 = self.dec1_reduce(torch.cat([y1, x1], dim=1))
        y1 = self.dec1(y1)
        y0 = self.up0(y1)
        y0 = self.dec0_reduce(torch.cat([y0, x0], dim=1))
        y0 = self.dec0(y0)
        features = self._crop(y0, original_shape)
        residual = self._crop(self.head(y0), original_shape)
        if not self.add_input_residual:
            return residual, features
        return interf[:, : residual.shape[1]] + residual, features

    def forward(self, interf: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_features(interf)
        return output


class ConditionalVelocityUNet(nn.Module):
    """Velocity model v_theta(x_t, condition, t) for conditional rectified flow."""

    def __init__(
        self,
        base_channels: int = 32,
        positive_condition_channels: int = 0,
        line_aux: bool = False,
    ) -> None:
        super().__init__()
        if positive_condition_channels < 0:
            raise ValueError("positive_condition_channels must be non-negative")
        self.positive_condition_channels = positive_condition_channels
        self.line_aux = line_aux
        self.net = ResidualSpectrogramUNet(
            in_channels=5 + positive_condition_channels,
            out_channels=2,
            base_channels=base_channels,
            add_input_residual=False,
        )
        self.line_aux_head = (
            nn.Sequential(
                nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(base_channels, 1, kernel_size=1),
            )
            if line_aux
            else None
        )
        nn.init.zeros_(self.net.head.weight)
        nn.init.zeros_(self.net.head.bias)
        if self.line_aux_head is not None:
            nn.init.zeros_(self.line_aux_head[-1].weight)
            nn.init.zeros_(self.line_aux_head[-1].bias)

    def _prepare_positive_condition(
        self,
        x_t: torch.Tensor,
        positive_condition: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.positive_condition_channels == 0:
            if positive_condition is not None:
                raise ValueError("positive_condition was provided but this model has no positive condition channels")
            return None
        if positive_condition is None:
            return x_t.new_zeros(
                (x_t.shape[0], self.positive_condition_channels, x_t.shape[-2], x_t.shape[-1])
            )
        if positive_condition.shape[1] != self.positive_condition_channels:
            raise ValueError(
                "positive_condition channel mismatch: "
                f"expected {self.positive_condition_channels}, got {positive_condition.shape[1]}"
            )
        if positive_condition.shape[-2] != x_t.shape[-2]:
            raise ValueError("positive_condition height must match x_t")
        if positive_condition.shape[-1] == 1 and x_t.shape[-1] != 1:
            positive_condition = positive_condition.expand(-1, -1, -1, x_t.shape[-1])
        if positive_condition.shape[-1] != x_t.shape[-1]:
            raise ValueError("positive_condition width must match x_t or be 1")
        return positive_condition.to(device=x_t.device, dtype=x_t.dtype)

    def forward(
        self,
        x_t: torch.Tensor,
        condition: torch.Tensor,
        t: torch.Tensor,
        positive_condition: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        t_map = t.view(-1, 1, 1, 1).expand(-1, 1, x_t.shape[-2], x_t.shape[-1])
        parts = [x_t, condition, t_map]
        prepared_positive_condition = self._prepare_positive_condition(x_t, positive_condition)
        if prepared_positive_condition is not None:
            parts.append(prepared_positive_condition)
        model_input = torch.cat(parts, dim=1)
        if self.line_aux_head is None:
            velocity = self.net(model_input)
            if return_aux:
                return velocity, {}
            return velocity
        velocity, features = self.net.forward_with_features(model_input)
        line_logits_map = self.line_aux_head(features)
        line_logits = line_logits_map.mean(dim=-1, keepdim=True)
        if return_aux:
            return velocity, {"line_logits": line_logits, "line_logits_map": line_logits_map}
        return velocity


def conditional_velocity_positive_channels_from_state_dict(state_dict: dict[str, torch.Tensor]) -> int:
    stem_weight = state_dict.get("net.stem.weight")
    if stem_weight is None:
        return 0
    return max(0, int(stem_weight.shape[1]) - 5)


def conditional_velocity_has_line_aux_state(state_dict: dict[str, torch.Tensor]) -> bool:
    return any(key.startswith("line_aux_head.") for key in state_dict)


class LineGateDetector(nn.Module):
    """Lightweight detector that predicts persistent target-line frequencies."""

    def __init__(self, in_channels: int = 8, base_channels: int = 16) -> None:
        super().__init__()
        self.stem = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.block0 = SeparableResidualBlock(base_channels)
        self.down = nn.Conv2d(base_channels, base_channels * 2, kernel_size=(3, 1), padding=(1, 0))
        self.block1 = SeparableResidualBlock(base_channels * 2)
        self.freq_net = nn.Sequential(
            nn.Conv1d(base_channels * 2, base_channels * 2, kernel_size=5, padding=2, groups=base_channels * 2),
            nn.GELU(),
            nn.Conv1d(base_channels * 2, base_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(base_channels, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.stem(features)
        x = self.block0(x)
        x = self.block1(self.down(x))
        x = x.mean(dim=-1)
        return self.freq_net(x)[:, :, :, None]


class FastLineGateDetector(nn.Module):
    """Time-collapsed 1D line detector for low-jitter real-time inference."""

    def __init__(self, in_channels: int = 8, base_channels: int = 16) -> None:
        super().__init__()
        summary_channels = in_channels * 3
        self.freq_net = nn.Sequential(
            nn.Conv1d(summary_channels, base_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(base_channels, base_channels, kernel_size=5, padding=2, groups=base_channels),
            nn.GELU(),
            nn.Conv1d(base_channels, base_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(base_channels, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        mean = features.mean(dim=-1)
        abs_mean = features.abs().mean(dim=-1)
        abs_max = features.abs().amax(dim=-1)
        x = torch.cat([mean, abs_mean, abs_max], dim=1)
        return self.freq_net(x)[:, :, :, None]


def make_line_gate_detector(
    detector_type: str = "conv2d",
    *,
    base_channels: int = 16,
) -> nn.Module:
    if detector_type == "conv2d":
        return LineGateDetector(base_channels=base_channels)
    if detector_type == "fast1d":
        return FastLineGateDetector(base_channels=base_channels)
    raise ValueError(f"unknown line gate detector type: {detector_type}")


def line_gate_detector_features(
    interf: torch.Tensor,
    background: torch.Tensor,
    peak: torch.Tensor,
) -> torch.Tensor:
    """Build detector features from deploy-time tensors only."""

    return torch.cat([interf, background, peak, peak - background], dim=1)


def detector_logits_to_gate(
    logits: torch.Tensor,
    width: int,
    *,
    threshold: float | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    probs = torch.sigmoid(logits / temperature)
    if threshold is not None:
        probs = (probs >= threshold).to(probs.dtype)
    return probs.expand(-1, 2, -1, width)


def apply_line_frequency_prior(
    gate: torch.Tensor,
    *,
    min_bin: int | None = None,
    max_bin: int | None = None,
) -> torch.Tensor:
    """Constrain line gates to the train-set target frequency support."""

    if min_bin is None and max_bin is None:
        return gate
    height = gate.shape[-2]
    start = 0 if min_bin is None else max(0, min_bin)
    stop = height - 1 if max_bin is None else min(height - 1, max_bin)
    if start > stop:
        return gate * 0.0
    prior = torch.zeros_like(gate)
    prior[..., start : stop + 1, :] = 1.0
    return gate * prior


def boost_line_gate_with_prior_nms(
    gate: torch.Tensor,
    *,
    topk: int = 0,
    radius: int = 0,
    boost: float = 0.0,
    min_bin: int | None = None,
    max_bin: int | None = None,
) -> torch.Tensor:
    """Promote the strongest detector lines inside the prior band."""

    if topk <= 0 or boost <= 0.0:
        return gate
    height = gate.shape[-2]
    start = 0 if min_bin is None else max(0, min_bin)
    stop = height - 1 if max_bin is None else min(height - 1, max_bin)
    if start > stop:
        return gate

    score = gate[:, :1, :, :].mean(dim=(1, 3))
    work = score.clone()
    prior = torch.zeros_like(work, dtype=torch.bool)
    prior[:, start : stop + 1] = True
    work = work.masked_fill(~prior, -1e9)
    boost_mask = torch.zeros_like(work, dtype=torch.bool)
    for _ in range(topk):
        centers = torch.argmax(work, dim=1)
        values = work.gather(1, centers[:, None])[:, 0]
        active = values > -1e8
        for batch_index in range(work.shape[0]):
            if not bool(active[batch_index]):
                continue
            center = int(centers[batch_index])
            left = max(start, center - radius)
            right = min(stop, center + radius)
            boost_mask[batch_index, left : right + 1] = True
            work[batch_index, left : right + 1] = -1e9

    boost_gate = boost_mask[:, None, :, None].to(gate.dtype).expand_as(gate) * boost
    return torch.maximum(gate, boost_gate)


def attenuate_outside_frequency_prior(
    pred: torch.Tensor,
    *,
    min_bin: int | None = None,
    max_bin: int | None = None,
    outside_scale: float = 1.0,
) -> torch.Tensor:
    """Suppress off-prior residual speckle while preserving the target band."""

    if outside_scale >= 1.0 or (min_bin is None and max_bin is None):
        return pred
    height = pred.shape[-2]
    start = 0 if min_bin is None else max(0, min_bin)
    stop = height - 1 if max_bin is None else min(height - 1, max_bin)
    if start > stop:
        return pred * outside_scale
    scale = torch.full_like(pred, outside_scale)
    scale[..., start : stop + 1, :] = 1.0
    return pred * scale


def apply_line_continuity_floor(
    pred: torch.Tensor,
    reference: torch.Tensor,
    gate: torch.Tensor,
    *,
    floor_ratio: float = 0.0,
    quantile: float = 0.75,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Fill weak time bins on selected frequency lines without changing phase."""

    if floor_ratio <= 0.0:
        return pred
    pred_mag = complex_magnitude(pred, eps=eps)
    ref_mag = complex_magnitude(reference, eps=eps)
    line_level = torch.quantile(ref_mag, quantile, dim=-1, keepdim=True)
    gate_weight = gate[:, :1].mean(dim=1).clamp(0.0, 1.0)
    floor = floor_ratio * line_level * gate_weight
    scale = torch.maximum(torch.ones_like(pred_mag), floor / pred_mag.clamp_min(eps))
    return pred * scale[:, None, :, :]


class PeakGatedSpectrogramUNet(nn.Module):
    """Two-branch restorer for sparse narrowband targets plus background cleanup."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        self.net = ResidualSpectrogramUNet(
            in_channels=2,
            out_channels=5,
            base_channels=base_channels,
            add_input_residual=False,
        )

    def forward(self, interf: torch.Tensor, return_aux: bool = False):
        output = self.net(interf)
        background_residual = output[:, 0:2]
        peak_residual = output[:, 2:4]
        gate_logits = output[:, 4:5]
        pred = peak_gated_forward_with_gate_control(
            interf,
            background_residual,
            peak_residual,
            gate_logits,
        )
        gate = torch.sigmoid(gate_logits)
        if not return_aux:
            return pred
        return pred, {
            "gate_logits": gate_logits,
            "gate": gate,
            "background_residual": background_residual,
            "peak_residual": peak_residual,
        }


def peak_gated_forward_with_gate_control(
    interf: torch.Tensor,
    background_residual: torch.Tensor,
    peak_residual: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_threshold: float | None = None,
    gate_temperature: float = 1.0,
) -> torch.Tensor:
    gate = torch.sigmoid(gate_logits / gate_temperature)
    if gate_threshold is not None:
        gate = (gate >= gate_threshold).to(gate.dtype)
    return interf + background_residual + gate * peak_residual


def complex_magnitude(stft: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(stft[:, 0].square() + stft[:, 1].square() + eps)


@dataclass(frozen=True)
class LossWeights:
    complex_l1: float = 1.0
    residual_l1: float = 0.5
    logmag_l1: float = 0.1
    raw_focus: float = 4.0
    residual_focus: float = 1.5
    interference_suppression: float = 0.2
    peak_focus: float = 0.0
    peak_quantile: float = 0.985
    peak_mag_l1: float = 0.0
    line_focus: float = 0.0
    line_freq_quantile: float = 0.985
    line_false_positive: float = 0.0


def normalized_map(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    flat = values.flatten(start_dim=1)
    max_values = flat.max(dim=1).values.clamp_min(eps)
    return values / max_values[:, None, None]


def spectral_training_weight(raw: torch.Tensor, interf: torch.Tensor, weights: LossWeights) -> torch.Tensor:
    raw_mag = complex_magnitude(raw)
    residual_mag = complex_magnitude(raw - interf)
    focus = 1.0
    focus = focus + weights.raw_focus * normalized_map(raw_mag)
    focus = focus + weights.residual_focus * normalized_map(residual_mag)
    if weights.peak_focus > 0:
        flat = raw_mag.flatten(start_dim=1)
        threshold = torch.quantile(flat, weights.peak_quantile, dim=1)
        peak_mask = (raw_mag >= threshold[:, None, None]).to(raw_mag.dtype)
        focus = focus + weights.peak_focus * peak_mask
    if weights.line_focus > 0:
        line_mask = raw_persistent_line_mask(raw, weights.line_freq_quantile)[:, 0]
        focus = focus + weights.line_focus * line_mask
    return focus[:, None, :, :]


def raw_peak_mask(raw: torch.Tensor, quantile: float = 0.985) -> torch.Tensor:
    raw_mag = complex_magnitude(raw)
    threshold = torch.quantile(raw_mag.flatten(start_dim=1), quantile, dim=1)
    return (raw_mag >= threshold[:, None, None]).to(raw.dtype)[:, None, :, :]


def raw_persistent_line_mask(raw: torch.Tensor, freq_quantile: float = 0.985) -> torch.Tensor:
    raw_mag = complex_magnitude(raw)
    line_score = raw_mag.mean(dim=2)
    threshold = torch.quantile(line_score, freq_quantile, dim=1)
    line_mask = (line_score >= threshold[:, None]).to(raw.dtype)
    return line_mask[:, None, :, None].expand(-1, 1, -1, raw_mag.shape[-1])


def line_false_positive_loss(pred: torch.Tensor, raw: torch.Tensor, freq_quantile: float = 0.985) -> torch.Tensor:
    raw_line_mask = raw_persistent_line_mask(raw, freq_quantile)[:, 0]
    non_line_mask = 1.0 - raw_line_mask
    overshoot = torch.relu(complex_magnitude(pred) - complex_magnitude(raw))
    return torch.sum(overshoot * non_line_mask) / non_line_mask.sum().clamp_min(1.0)


def line_mask_frequency_target(raw: torch.Tensor, freq_quantile: float = 0.985) -> torch.Tensor:
    return raw_persistent_line_mask(raw, freq_quantile)[..., :1]


def focal_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * target + (1.0 - probs) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return (alpha_t * (1.0 - p_t).pow(gamma) * bce).mean()


def focal_tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.3,
    beta: float = 0.7,
    gamma: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.ndim))
    true_positive = torch.sum(probs * target, dim=dims)
    false_positive = torch.sum(probs * (1.0 - target), dim=dims)
    false_negative = torch.sum((1.0 - probs) * target, dim=dims)
    tversky = (true_positive + eps) / (true_positive + alpha * false_positive + beta * false_negative + eps)
    return (1.0 - tversky).pow(gamma).mean()


def line_gate_detector_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    focal_weight: float = 1.0,
    tversky_weight: float = 0.5,
    count_weight: float = 0.05,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
    tversky_alpha: float = 0.3,
    tversky_beta: float = 0.7,
    tversky_gamma: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    focal = focal_bce_with_logits(logits, target, alpha=focal_alpha, gamma=focal_gamma)
    tversky = focal_tversky_loss(
        logits,
        target,
        alpha=tversky_alpha,
        beta=tversky_beta,
        gamma=tversky_gamma,
    )
    probs = torch.sigmoid(logits)
    pred_count = probs.sum(dim=(1, 2, 3))
    target_count = target.sum(dim=(1, 2, 3))
    count = torch.mean(torch.abs(pred_count - target_count) / target.shape[-2])
    loss = focal_weight * focal + tversky_weight * tversky + count_weight * count
    metrics = {
        "loss": float(loss.detach().cpu()),
        "loss_focal": float(focal.detach().cpu()),
        "loss_tversky": float(tversky.detach().cpu()),
        "loss_count": float(count.detach().cpu()),
    }
    return loss, metrics


def weighted_l1(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(pred - target) * weight)


def restoration_loss(
    pred: torch.Tensor,
    raw: torch.Tensor,
    interf: torch.Tensor,
    weights: LossWeights | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or LossWeights()
    target_residual = raw - interf
    pred_residual = pred - interf
    spectral_weight = spectral_training_weight(raw, interf, weights)
    complex_l1 = weighted_l1(pred, raw, spectral_weight)
    residual_l1 = weighted_l1(pred_residual, target_residual, spectral_weight)
    pred_mag = complex_magnitude(pred)
    raw_mag = complex_magnitude(raw)
    interf_mag = complex_magnitude(interf)
    mag_weight = spectral_weight[:, 0]
    logmag_l1 = torch.mean(torch.abs(torch.log1p(pred_mag) - torch.log1p(raw_mag)) * mag_weight)
    interference_map = normalized_map(torch.relu(interf_mag - raw_mag))
    interference_suppression = torch.mean(interference_map * pred_mag)
    flat_raw_mag = raw_mag.flatten(start_dim=1)
    peak_threshold = torch.quantile(flat_raw_mag, weights.peak_quantile, dim=1)
    peak_mask = (raw_mag >= peak_threshold[:, None, None]).to(raw_mag.dtype)
    peak_mag_l1 = torch.sum(torch.abs(pred_mag - raw_mag) * peak_mask) / peak_mask.sum().clamp_min(1.0)
    line_false_positive = line_false_positive_loss(pred, raw, weights.line_freq_quantile)
    loss = (
        weights.complex_l1 * complex_l1
        + weights.residual_l1 * residual_l1
        + weights.logmag_l1 * logmag_l1
        + weights.interference_suppression * interference_suppression
        + weights.peak_mag_l1 * peak_mag_l1
        + weights.line_false_positive * line_false_positive
    )
    pred_mse = F.mse_loss(pred, raw)
    input_mse = F.mse_loss(interf, raw)
    metrics = {
        "loss": float(loss.detach().cpu()),
        "loss_complex_l1": float(complex_l1.detach().cpu()),
        "loss_residual_l1": float(residual_l1.detach().cpu()),
        "loss_logmag_l1": float(logmag_l1.detach().cpu()),
        "loss_interference_suppression": float(interference_suppression.detach().cpu()),
        "loss_peak_mag_l1": float(peak_mag_l1.detach().cpu()),
        "loss_line_false_positive": float(line_false_positive.detach().cpu()),
        "pred_mse": float(pred_mse.detach().cpu()),
        "input_mse": float(input_mse.detach().cpu()),
    }
    return loss, metrics


def peak_gated_restoration_loss(
    pred: torch.Tensor,
    raw: torch.Tensor,
    interf: torch.Tensor,
    gate_logits: torch.Tensor,
    weights: LossWeights | None = None,
    gate_bce_weight: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or LossWeights()
    loss, metrics = restoration_loss(pred, raw, interf, weights)
    mask = raw_peak_mask(raw, weights.peak_quantile)
    gate_bce = F.binary_cross_entropy_with_logits(gate_logits, mask)
    total = loss + gate_bce_weight * gate_bce
    metrics["loss"] = float(total.detach().cpu())
    metrics["loss_gate_bce"] = float(gate_bce.detach().cpu())
    return total, metrics
