"""Shared train/evaluation loss and previews for the optional RGB branch."""

from pathlib import Path

import torch
from torch import nn
from torchvision.utils import save_image


def masked_rgb_l1(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Average over valid pixels, all three colors and all future waypoints."""
    if prediction.shape != target.shape or valid.shape != target[:, :, :1].shape:
        raise ValueError(f"Incompatible RGB shapes: {prediction.shape}, {target.shape}, {valid.shape}")
    error = (prediction - target).abs()
    return (error * valid).sum() / (valid.sum() * target.size(2)).clamp_min(1)


def joint_loss(
    model: nn.Module,
    memory_tokens: torch.Tensor,
    flow_loss: torch.Tensor,
    rgb_targets: list[torch.Tensor],
    rgb_loss_weight: float | None,
):
    """Return total loss, raw RGB loss and a detached prediction for logging."""
    if rgb_loss_weight is None:
        return flow_loss, None, None

    # Only observations enter the predictor. Gradients flow back through the memory.
    token = model("visual_token", memory_tokens=memory_tokens)
    prediction = model("future_rgb", visual_token=token)
    target, valid = rgb_targets
    rgb_loss = masked_rgb_l1(
        prediction, target.to(prediction.device), valid.to(prediction.device)
    )
    return flow_loss + rgb_loss_weight * rgb_loss, rgb_loss, prediction.detach()


def save_rgb_preview(prediction, rgb_targets, project_folder, split, epoch, batch_index):
    """Show one sample in chronological order, ground truth above predictions."""
    target, valid = rgb_targets
    frames = torch.cat([target[0], prediction[0].cpu() * valid[0]])
    folder = Path(project_folder) / "visualize" / split / f"epoch{epoch}"
    folder.mkdir(parents=True, exist_ok=True)
    save_image(frames, folder / f"future_rgb_{batch_index}.png", nrow=target.size(1))
