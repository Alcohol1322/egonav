import os
import time
import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchdiffeq
import wandb
import yaml
from flownav.visualizing.plot import plot_trajs_and_points


class EMAModel:
    """
    Exponential Moving Average of models weights
    """

    def __init__(
        self,
        model,
        update_after_step=0,
        inv_gamma=1.0,
        power=2 / 3,
        min_value=0.0,
        max_value=0.9999,
        device=None,
    ):
        """
        @crowsonkb's notes on EMA Warmup:
            If gamma=1 and power=1, implements a simple average. gamma=1, power=2/3 are good values for models you plan
            to train for a million or more steps (reaches decay factor 0.999 at 31.6K steps, 0.9999 at 1M steps),
            gamma=1, power=3/4 for models you plan to train for less (reaches decay factor 0.999 at 10K steps, 0.9999
            at 215.4k steps).
        Args:
            inv_gamma (float): Inverse multiplicative factor of EMA warmup. Default: 1.
            power (float): Exponential factor of EMA warmup. Default: 2/3.
            min_value (float): The minimum EMA decay rate. Default: 0.
        """

        self.averaged_model = copy.deepcopy(model).eval()
        self.averaged_model.requires_grad_(False)

        self.update_after_step = update_after_step
        self.inv_gamma = inv_gamma
        self.power = power
        self.min_value = min_value
        self.max_value = max_value

        if device is not None:
            self.averaged_model = self.averaged_model.to(device=device)

        self.decay = 0.0
        self.optimization_step = 0

    def get_decay(self, optimization_step):
        """
        Compute the decay factor for the exponential moving average.
        """
        step = max(0, optimization_step - self.update_after_step - 1)
        value = 1 - (1 + step / self.inv_gamma) ** -self.power

        if step <= 0:
            return 0.0

        return max(self.min_value, min(value, self.max_value))

    @torch.no_grad()
    def step(self, new_model):
        ema_state_dict = {}
        ema_params = self.averaged_model.state_dict()

        self.decay = self.get_decay(self.optimization_step)

        for key, param in new_model.named_parameters():
            if isinstance(param, dict):
                continue
            try:
                ema_param = ema_params[key]
            except KeyError:
                ema_param = param.float().clone() if param.ndim == 1 else copy.deepcopy(param)
                ema_params[key] = ema_param

            if not param.requires_grad:
                ema_params[key].copy_(param.to(dtype=ema_param.dtype).data)
                ema_param = ema_params[key]
            else:
                ema_param.mul_(self.decay)
                ema_param.add_(param.data.to(dtype=ema_param.dtype), alpha=1 - self.decay)

            ema_state_dict[key] = ema_param

        for key, param in new_model.named_buffers():
            ema_state_dict[key] = param

        self.averaged_model.load_state_dict(ema_state_dict, strict=False)
        self.optimization_step += 1



        
def prepare_observations(rgb, depth, semantic, device, transform, depth_transform):
    """Transfer compact observations before applying the existing normalizers."""
    rgb = rgb.to(device, non_blocking=True)
    depth = depth.to(device, non_blocking=True)
    semantic = semantic.to(device, non_blocking=True)
    if rgb.dtype == torch.uint8:
        # Tensor division matches CPU to_tensor for every uint8 value.
        rgb = rgb.float().div_(torch.full((), 255.0, device=rgb.device))
    return transform(rgb), depth_transform(depth), semantic


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def from_numpy(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array).float()


def load_data_stats() -> dict:
    with open(
        os.path.join(os.path.dirname(__file__), "../data/data_config.yaml"), "r"
    ) as f:
        data_config = yaml.safe_load(f)
    action_stats = {}
    for key in data_config["action_stats"]:
        action_stats[key] = np.array(data_config["action_stats"][key])
    return action_stats


ACTION_STATS = load_data_stats()


def action_reduce(
    unreduced_loss: torch.Tensor, action_mask: torch.Tensor
) -> torch.Tensor:
    # Reduce over non-batch dimensions to get loss per batch element
    while unreduced_loss.dim() > 1:
        unreduced_loss = unreduced_loss.mean(dim=-1)
    assert unreduced_loss.shape == action_mask.shape, (
        f"{unreduced_loss.shape} != {action_mask.shape}"
    )
    return (unreduced_loss * action_mask).mean() / (action_mask.mean() + 1e-2)



def rotation_6d_to_matrix(rotation_6d: torch.Tensor) -> torch.Tensor:
    x_axis = F.normalize(rotation_6d[..., :3], dim=-1)

    y_axis = rotation_6d[..., 3:]
    y_axis = y_axis - (x_axis * y_axis).sum(dim=-1, keepdim=True) * x_axis
    y_axis = F.normalize(y_axis, dim=-1)

    z_axis = torch.cross(x_axis, y_axis, dim=-1)
    return torch.stack([x_axis, y_axis, z_axis], dim=-1)


@torch.no_grad()
def compute_losses(
    ema_model: nn.Module,
    batch_obs_rgb: torch.Tensor,
    batch_obs_depth: torch.Tensor,
    batch_obs_semantic: torch.Tensor,
    batch_action_label: torch.Tensor,
    device: torch.device,
    use_wandb: bool,
) -> dict[str, torch.Tensor]:
    pred_horizon = batch_action_label.shape[1]
    action_dim = batch_action_label.shape[2]

    model_output_dict = model_output(
        model=ema_model,
        batch_obs_rgb=batch_obs_rgb,
        batch_obs_depth=batch_obs_depth,
        batch_obs_semantic=batch_obs_semantic,
        pred_horizon=pred_horizon,
        action_dim=action_dim,
        num_samples=1,
        device=device,
        use_wandb=use_wandb,
    )

    # [B, T, 9]：XYZ + rotation_6d
    pred_actions = model_output_dict["actions"].float()
    true_actions = batch_action_label.to(device=device, dtype=torch.float32)

    assert pred_actions.shape == true_actions.shape, (
        f"{pred_actions.shape} != {true_actions.shape}"
    )

    # 1. XY position MSE
    xy_mse = F.mse_loss(
        pred_actions[..., :2],
        true_actions[..., :2],
    )

    # 2. XYZ position MSE
    xyz_mse = F.mse_loss(
        pred_actions[..., :3],
        true_actions[..., :3],
    )

    # 6d rotation transforms to rotation matrix
    pred_rotations = rotation_6d_to_matrix(pred_actions[..., 3:])
    true_rotations = rotation_6d_to_matrix(true_actions[..., 3:])

    # 3. error between predicted and true rotation matrices, in degrees
    relative_rotations = pred_rotations.transpose(-1, -2) @ true_rotations
    traces = relative_rotations.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos_angles = ((traces - 1.0) / 2.0).clamp(-1.0, 1.0)
    rotation_error = torch.rad2deg(torch.acos(cos_angles)).mean()

    # 4. Yaw error
    pred_yaw = torch.atan2(
        pred_rotations[..., 1, 0],
        pred_rotations[..., 0, 0],
    )
    true_yaw = torch.atan2(
        true_rotations[..., 1, 0],
        true_rotations[..., 0, 0],
    )

    # use the shortest angle difference
    # e.g., the error between 179° and -179° is 2°
    yaw_diff = pred_yaw - true_yaw
    yaw_diff = torch.atan2(torch.sin(yaw_diff), torch.cos(yaw_diff))
    yaw_error = torch.rad2deg(yaw_diff.abs()).mean()

    # 5. cosine similarity: only use XY position for cosine similarity
    pred_xy = pred_actions[..., :2]
    true_xy = true_actions[..., :2]

    waypoints_cos_sim = F.cosine_similarity(pred_xy, true_xy, dim=-1).mean()

    # 6. cosine similarity: flatten the trajectory and compute cosine similarity
    trajectory_cos_sim = F.cosine_similarity(
        pred_xy.flatten(start_dim=1),
        true_xy.flatten(start_dim=1),
        dim=-1,
    ).mean()

    return {
        "xy_mse": xy_mse,
        "xyz_mse": xyz_mse,
        "rotation_error": rotation_error,
        "yaw_error": yaw_error,
        "waypoints_cos_sim": waypoints_cos_sim,
        "trajectory_cos_sim": trajectory_cos_sim,
    }


def normalize_data(data: np.ndarray, stats: dict) -> np.ndarray:
    ndata = (data - stats["min"]) / (stats["max"] - stats["min"])
    ndata = ndata * 2 - 1
    return ndata


def unnormalize_data(ndata, stats) -> np.ndarray:
    ndata = (ndata + 1) / 2
    data = ndata * (stats["max"] - stats["min"]) + stats["min"]
    return data


def get_delta(actions: np.ndarray) -> np.ndarray:
    origin = np.zeros(
        (actions.shape[0], 1, actions.shape[-1]),
        dtype=actions.dtype,
    )
    origin[..., 3:] = [1, 0, 0, 0, 1, 0]

    ex_actions = np.concatenate([origin, actions], axis=1)

    # XYZ
    delta_positions = ex_actions[:, 1:, :3] - ex_actions[:, :-1, :3]

    # translate 6d representation to rotation matrix
    x_axis = ex_actions[..., 3:6]
    y_axis = ex_actions[..., 6:9]
    z_axis = np.cross(x_axis, y_axis)
    rotations = np.stack([x_axis, y_axis, z_axis], axis=-1)

    delta_rotations = (
        np.swapaxes(rotations[:, :-1], -1, -2) @ rotations[:, 1:]
    )

    # convert to 6d presentation by taking the first two columns
    delta_rotation_6d = np.concatenate(
        [
            delta_rotations[..., :, 0],
            delta_rotations[..., :, 1],
        ],
        axis=-1,
    )

    delta = np.concatenate(
        [delta_positions, delta_rotation_6d],
        axis=-1,
    )
    return delta



def get_action(ndeltas, action_stats=ACTION_STATS) -> torch.Tensor:
    """Reconstruct waypoint positions and orientations from normalized increments."""
    device = ndeltas.device

    ndeltas = ndeltas.reshape(ndeltas.shape[0], -1, 9)
    ndeltas = to_numpy(ndeltas)
    deltas = unnormalize_data(ndeltas, action_stats)

    actions = np.empty_like(deltas)

    # Accumulate translation increments.
    actions[..., :3] = np.cumsum(deltas[..., :3], axis=1)

    # Orthonormalize the predicted 6D rotation representation.
    x_axis = deltas[..., 3:6]
    y_axis = deltas[..., 6:9]

    x_axis = x_axis / np.maximum(
        np.linalg.norm(x_axis, axis=-1, keepdims=True), 1e-8
    )
    y_axis = y_axis - (
        np.sum(x_axis * y_axis, axis=-1, keepdims=True) * x_axis
    )
    y_axis = y_axis / np.maximum(
        np.linalg.norm(y_axis, axis=-1, keepdims=True), 1e-8
    )

    # Construct relative rotation matrices using the axes as columns.
    z_axis = np.cross(x_axis, y_axis)
    delta_rotations = np.stack([x_axis, y_axis, z_axis], axis=-1)

    # The current observation frame has identity rotation in its own coordinates.
    rotation = np.tile(
        np.eye(3, dtype=deltas.dtype),
        (deltas.shape[0], 1, 1),
    )

    # Compose successive rotations to recover orientations in the current frame.
    for i in range(deltas.shape[1]):
        rotation = rotation @ delta_rotations[:, i]

        # Store the first two columns as the 6D rotation representation.
        actions[:, i, 3:] = np.concatenate(
            [rotation[:, :, 0], rotation[:, :, 1]],
            axis=-1,
        )

    return from_numpy(actions).to(device)


def model_output(
    model: nn.Module,
    batch_obs_rgb: torch.Tensor,
    batch_obs_depth: torch.Tensor,
    batch_obs_semantic: torch.Tensor,
    pred_horizon: int,
    action_dim: int,
    num_samples: int,
    device: torch.device,
    use_wandb: bool,
) -> dict[str, torch.Tensor]:
    obs_cond = model(
        func_name="vision_encoder",
        obs_rgb=batch_obs_rgb,
        obs_depth=batch_obs_depth,
        obs_semantic=batch_obs_semantic,
    )
    obs_cond = obs_cond.repeat_interleave(num_samples, dim=0)

    with torch.no_grad():
        start_time = time.time()

        # Exploration
        output = torch.randn((len(obs_cond), pred_horizon, action_dim), device=device)
        traj = torchdiffeq.odeint(
            lambda t, x: model.forward(
                func_name="noise_pred_net", 
                sample=x, 
                timestep=t.unsqueeze(-1).repeat(x.shape[0]),
                global_cond=obs_cond
            ),
            output,
            torch.linspace(0, 1, 10, device=device),
            atol=1e-4,
            rtol=1e-4,
            method="euler",
        )
        actions = get_action(traj[-1], ACTION_STATS)
        proc_time = time.time() - start_time
        mean_proc_time = proc_time / output.shape[0]
        if use_wandb:
            wandb.log({"Mean Processing Time UC": mean_proc_time})
            wandb.log({"Processing Time UC": proc_time})

    return {
        "actions": actions,
    }

import colorsys

from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from flownav.data.generate_videos import CLASS_NAMES, colorize_depth

@torch.no_grad()
def visualize_action_distribution(
    ema_model: nn.Module,
    batch_obs_rgb: torch.Tensor,
    batch_obs_depth: torch.Tensor,
    batch_obs_semantic: torch.Tensor,
    batch_viz_obs_rgb: torch.Tensor,
    batch_viz_obs_depth: torch.Tensor,
    batch_viz_obs_semantic: torch.Tensor,
    batch_action_label: torch.Tensor,
    device: torch.device,
    eval_type: str,
    project_folder: str,
    epoch: int,
    num_images_log: int,
    num_samples: int = 30,
    use_wandb: bool = True,
    depth_max: float = 10.0,
) -> None:
    # Create visualization directory.
    visualize_path = os.path.join(
        project_folder,
        "visualize",
        eval_type,
        f"epoch{epoch}",
        "action_sampling_prediction",
    )
    if not os.path.isdir(visualize_path):
        os.makedirs(visualize_path)

    # Select visualization samples.
    max_batch_size = batch_obs_rgb.shape[0]
    num_images_log = min(num_images_log, max_batch_size)
    batch_obs_rgb = batch_obs_rgb[:num_images_log]
    batch_obs_depth = batch_obs_depth[:num_images_log]
    batch_obs_semantic = batch_obs_semantic[:num_images_log]
    batch_action_label = batch_action_label[:num_images_log]

    wandb_list = []
    pred_horizon = batch_action_label.shape[1]
    action_dim = batch_action_label.shape[2]

    # Split into batches.
    batch_obs_rgb_list = torch.split(batch_obs_rgb, max_batch_size, dim=0)
    batch_obs_depth_list = torch.split(batch_obs_depth, max_batch_size, dim=0)
    batch_obs_semantic_list = torch.split(
        batch_obs_semantic, max_batch_size, dim=0
    )
    actions_list = []

    # Generate trajectories.
    for obs_rgb, obs_depth, obs_semantic in zip(
        batch_obs_rgb_list,
        batch_obs_depth_list,
        batch_obs_semantic_list,
    ):
        model_output_dict = model_output(
            model=ema_model,
            batch_obs_rgb=obs_rgb,
            batch_obs_depth=obs_depth,
            batch_obs_semantic=obs_semantic,
            pred_horizon=pred_horizon,
            action_dim=action_dim,
            num_samples=num_samples,
            device=device,
            use_wandb=use_wandb,
        )
        actions_list.append(to_numpy(model_output_dict["actions"]))

    # Group generated trajectories by observation.
    actions_list = np.concatenate(actions_list, axis=0)
    actions_list = np.split(actions_list, num_images_log, axis=0)

    # Use the semantic palette from generate_videos.
    palette = np.zeros((256, 3), dtype=np.uint8)
    for label in range(1, len(CLASS_NAMES)):
        color = colorsys.hsv_to_rgb(
            ((label - 1) * 0.61803398875) % 1, 0.7, 1.0
        )
        palette[label] = [round(channel * 255) for channel in color]

    # Build the depth colorbar using the same mapping as the depth image.
    depth_values = np.linspace(0, depth_max, 256)[None, :]
    depth_colors = colorize_depth(depth_values, depth_max)[0] / 255.0
    depth_colormap = ListedColormap(depth_colors)

    # Plot.
    for i in range(num_images_log):
        fig, ax = plt.subplots(1, 4, figsize=(16, 6))

        # XY trajectories.
        pred_actions = actions_list[i]
        action_label = to_numpy(batch_action_label[i])
        traj_list = np.concatenate(
            [pred_actions, action_label[None]], axis=0
        )[..., :2]

        # Connect every trajectory to the current position.
        origin = np.zeros((len(traj_list), 1, 2))
        traj_list = np.concatenate([origin, traj_list], axis=1)

        plot_trajs_and_points(
            ax=ax[0],
            list_trajs=traj_list,
            list_points=[np.array([0, 0])],
            traj_colors=["tab:blue"] * len(pred_actions) + ["magenta"],
            point_colors=["black"],
            traj_labels=None,
            point_labels=None,
            quiver_freq=0,
            traj_alphas=[0.2] * len(pred_actions) + [1.0],
            point_alphas=[1.0],
        )
        ax[0].set_box_aspect(1)
        ax[0].set_xlabel("Local X")
        ax[0].set_ylabel("Local Y")
        ax[0].grid(alpha=0.2)
        ax[0].legend(
            handles=[
                Line2D([0], [0], color="tab:blue", label="Predicted samples"),
                Line2D([0], [0], color="magenta", label="Ground truth"),
                Line2D(
                    [0], [0], color="black", marker="o",
                    linestyle="none", label="Current position",
                ),
            ],
            loc="upper left",
            bbox_to_anchor=(0, -0.18),
            frameon=False,
            fontsize=8,
        )

        # RGB is already in [0, 1], before ImageNet standardization.
        rgb_image = np.moveaxis(to_numpy(batch_viz_obs_rgb[i]), 0, -1)
        ax[1].imshow(rgb_image)

        # Recover depth in meters from log(1 + depth) / log(101).
        depth_image = to_numpy(batch_viz_obs_depth[i, 0])
        depth_image = np.expm1(depth_image * np.log(101.0))
        ax[2].imshow(colorize_depth(depth_image, depth_max))

        colorbar_axis = ax[2].inset_axes([0, -0.12, 1, 0.04])
        fig.colorbar(
            plt.cm.ScalarMappable(
                norm=Normalize(0, depth_max),
                cmap=depth_colormap,
            ),
            cax=colorbar_axis,
            orientation="horizontal",
            label="Depth (m)",
        )
        colorbar_axis.tick_params(labelsize=8)
        ax[2].text(
            0.5, -0.32,
            f"Black: invalid / padding; clipped at {depth_max:g} m",
            transform=ax[2].transAxes,
            ha="center",
            fontsize=8,
        )

        # Semantic IDs: 0 is padding, 1..133 are real classes.
        semantic_labels = to_numpy(batch_viz_obs_semantic[i])
        ax[3].imshow(palette[semantic_labels], interpolation="nearest")
        ax[3].legend(
            handles=[
                Patch(
                    facecolor=palette[label] / 255.0,
                    label=CLASS_NAMES[label],
                )
                for label in np.unique(semantic_labels)
            ],
            loc="upper left",
            bbox_to_anchor=(0, -0.02),
            ncol=2,
            frameon=False,
            fontsize=8,
        )

        for axis, title in zip(
            ax, ["XY trajectories", "Current RGB", "Depth", "Semantic labels"]
        ):
            axis.set_title(title)
        for axis in ax[1:]:
            axis.axis("off")

        # Save locally and optionally upload to W&B.
        fig.subplots_adjust(
            left=0.05, right=0.99, top=0.9, bottom=0.32, wspace=0.25
        )
        save_path = os.path.join(visualize_path, f"sample_{i}.png")
        fig.savefig(save_path, bbox_inches="tight")
        if use_wandb:
            wandb_list.append(wandb.Image(save_path))
        plt.close(fig)

    if wandb_list and use_wandb:
        wandb.log({f"{eval_type}_action_samples": wandb_list}, commit=False)