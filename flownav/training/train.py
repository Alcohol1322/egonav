import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import tqdm
import wandb
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchvision import transforms
from flownav.training.future_rgb import joint_loss, save_rgb_preview
from flownav.training.logger import Logger
from flownav.training.utils import (
    prepare_observations,
    EMAModel,
    get_delta,
    normalize_data,
    ACTION_STATS,
    compute_losses,
    get_delta,
    normalize_data,
    visualize_action_distribution,
    to_numpy,
    from_numpy,
)


def train(
    model: nn.Module,
    ema_model: EMAModel,
    optimizer: Adam,
    dataloader: DataLoader,
    transform: transforms,
    depth_transform: transforms,
    device: torch.device,
    project_folder: str,
    epoch: int,
    print_log_freq: int = 100,
    wandb_log_freq: int = 10,
    image_log_freq: int = 1000,
    num_images_log: int = 8,
    use_wandb: bool = True,
    rgb_loss_weight: float | None = None,
):
    model.train()
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    base_model.vision_encoder.rgb_encoder.eval()
    num_batches = len(dataloader)


    xy_mse_logger = Logger(
        "xy_mse", "train", window_size=print_log_freq
    )
    xyz_mse_logger = Logger(
        "xyz_mse", "train", window_size=print_log_freq
    )
    rotation_error_deg_logger = Logger(
        "rotation_error", "train", window_size=print_log_freq
    )
    yaw_error_deg_logger = Logger(
        "yaw_error", "train", window_size=print_log_freq
    )
    waypoints_cos_sim_logger = Logger(
        "waypoints_cos_sim", "train", window_size=print_log_freq
    )
    trajectory_cos_sim_logger = Logger(
        "trajectory_cos_sim", "train", window_size=print_log_freq
    )

    loggers = {
        "xy_mse": xy_mse_logger,
        "xyz_mse": xyz_mse_logger,
        "rotation_error": rotation_error_deg_logger,
        "yaw_error": yaw_error_deg_logger,
        "waypoints_cos_sim": waypoints_cos_sim_logger,
        "trajectory_cos_sim": trajectory_cos_sim_logger,
    }

    with tqdm.tqdm(
        dataloader,
        desc=f"Train epoch {epoch}",
        leave=True,
        dynamic_ncols=True,
        colour="magenta",
    ) as tepoch:
        for i, data in enumerate(tepoch):
            obs_rgb, obs_depth, obs_semantic, actions, dataset_index, *rgb_targets = data

            # get the last obs rgb for visualization
            batch_viz_obs_rgb = obs_rgb[:, -1]
            batch_viz_obs_depth = obs_depth
            batch_viz_obs_semantic = obs_semantic

            batch_obs_rgb, batch_obs_depth, batch_obs_semantic = prepare_observations(
                obs_rgb, obs_depth, obs_semantic, device, transform, depth_transform
            )

            obs_cond = model(
                func_name="vision_encoder",
                obs_rgb=batch_obs_rgb,
                obs_depth=batch_obs_depth,
                obs_semantic=batch_obs_semantic,
            )
       
            # Keep actions on CPU for get_delta instead of copying them back.
            deltas = get_delta(to_numpy(actions))
            ndeltas = normalize_data(deltas, ACTION_STATS)
            naction = from_numpy(ndeltas).to(device, non_blocking=True)
            # Sample noise to add to actions
            noise = torch.randn(naction.shape, device=device)

            # Flow
            FM = ConditionalFlowMatcher(sigma=0.0)
            t, xt, ut = FM.sample_location_and_conditional_flow(x0=noise, x1=naction)
            vt = model(
                func_name="noise_pred_net", sample=xt, timestep=t, global_cond=obs_cond
            )

            # flow loss
            flow_loss = F.mse_loss(vt, ut)
            loss, rgb_loss, prediction = joint_loss(
                model, obs_cond, flow_loss, rgb_targets, rgb_loss_weight
            )


            # Optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update Exponential Moving Average of the model weights
            ema_model.step(model)

            # Logging
            metrics = {"total_loss": loss.item(), "flow_loss": flow_loss.item()}
            if rgb_loss is not None:
                metrics["rgb_loss"] = rgb_loss.item()
            tepoch.set_postfix(metrics)
            if use_wandb:
                wandb.log(metrics)

            if print_log_freq and i % print_log_freq == 0:
                losses = compute_losses(
                    ema_model=ema_model.averaged_model,
                    batch_obs_rgb=batch_obs_rgb,
                    batch_obs_depth=batch_obs_depth,
                    batch_obs_semantic=batch_obs_semantic,
                    batch_action_label=actions.to(device),
                    device=device,
                    use_wandb=use_wandb,
                )

                for key, value in losses.items():
                    if key in loggers:
                        logger = loggers[key]
                        logger.log_data(value.item())

                data_log = {}
                for key, logger in loggers.items():
                    data_log[logger.full_name()] = logger.latest()
                    if i % print_log_freq == 0 and print_log_freq != 0:
                        print(
                            f"(epoch {epoch}) (batch {i}/{num_batches - 1}) {logger.display()}"
                        )

                if use_wandb and i % wandb_log_freq == 0 and wandb_log_freq != 0:
                    wandb.log(data_log, commit=True)

            if image_log_freq != 0 and i % image_log_freq == 0:
                if prediction is not None:
                    save_rgb_preview(prediction, rgb_targets, project_folder, "train", epoch, i)
                visualize_action_distribution(
                    ema_model=ema_model.averaged_model,
                    batch_obs_rgb=batch_obs_rgb,
                    batch_obs_depth=batch_obs_depth,
                    batch_obs_semantic=batch_obs_semantic,
                    batch_viz_obs_rgb=batch_viz_obs_rgb,
                    batch_viz_obs_depth=batch_viz_obs_depth,
                    batch_viz_obs_semantic=batch_viz_obs_semantic,
                    batch_action_label=actions,
                    device=device,
                    eval_type="train",
                    project_folder=project_folder,
                    epoch=epoch,
                    num_images_log=num_images_log,
                    num_samples=16,
                    use_wandb=use_wandb,
                )
