import argparse
import os
import shutil
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from flownav.data.data_utils import resize_and_pad
from flownav.models.pmt.vit import ViT as DINOv3Encoder
from flownav.models.pmt.pmt import PMT as PMTSegmentationModel


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_DIR / "flownav" / "config" / "flownav.yaml"
DEFAULT_DATA_CONFIG = Path(__file__).with_name("data_config.yaml")

def load_model(
    backbone_path: Path,
    pmt_path: Path,
    image_resize_size: Tuple[int, int],
    device: torch.device,
):
    width, height = image_resize_size
    # load backbone DINOv3-s
    encoder = DINOv3Encoder(
        img_size=(height, width),
        backbone_name=backbone_path.as_posix(),
        frozen_encoder=True,
    )
    # load RePoE embedding periods
    periods = torch.tensor(encoder.backbone.config.nav_rope_periods)
    encoder.backbone.rope_embeddings.inv_freq.copy_(periods.reciprocal())

    # load PMT-S
    checkpoint = torch.load(pmt_path, map_location="cpu", weights_only=True)
    model = PMTSegmentationModel(
        encoder=encoder,
        num_classes=int(checkpoint["deployment_classes"]),
        num_q=200,
        num_blocks=6,
        interaction_indices=[2, 5, 8, 11],
        hidden_dim=384,
        masked_attn_enabled=False,
    )
    model_state_dict = {
        key.removeprefix("network."): value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith("network.")
    }
    incompatible = model.load_state_dict(model_state_dict, strict=False)

    # check miss keys and unexpected keys, ignoring DINOv3-s backbone keys
    missing_keys = [
        key
        for key in incompatible.missing_keys
        if not key.startswith("encoder.backbone.")
    ]
    if missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"PMT lacks keys:missing={missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )

    return model.eval().to(device)


def prepare_image(
    image: Image.Image,
    image_resize_size: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """return RGB tensor [3, H, W] and valid region mask [H, W]."""
    image_tensor = resize_and_pad(image, image_resize_size, data_type="rgb")

    # generate a white image[255,255,255]
    # with the same size as the original image
    valid_region_image = Image.new("RGB", image.size, color="white")
    valid_region_tensor = resize_and_pad(
        valid_region_image, image_resize_size, data_type="rgb"
    )
    valid_mask = valid_region_tensor[0].bool()
    return image_tensor, valid_mask


@torch.inference_mode()
def predict_semantic(
    model: torch.nn.Module,
    rgb_paths: list[Path],
    image_resize_size: Tuple[int, int],
    device: torch.device,
) -> np.ndarray:
    image_tensors = []
    valid_masks = []

    for rgb_path in rgb_paths:
        with Image.open(rgb_path) as image:
            image_tensor, valid_mask = prepare_image(image, image_resize_size)
        image_tensors.append(image_tensor)
        valid_masks.append(valid_mask)

    image_tensor = torch.stack(image_tensors, dim=0).to(device)  # [B, 3, H, W]
    valid_mask = torch.stack(valid_masks, dim=0)                # [B, H, W]

    mask_logits, class_logits = model(image_tensor)
    masks = F.interpolate(
        mask_logits[-1].float(),
        size=image_tensor.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).sigmoid()  # [B, Q, H, W]

    # softmax and remove the padding region, keep only real classes
    # 0 for padding, 1~N for real classes
    class_probs = class_logits[-1].float().softmax(dim=-1)[:, :, :-1]
    scores = torch.einsum("bqc,bqhw->bchw", class_probs, masks)

    semantic_labels = (scores.argmax(dim=1) + 1).to(torch.uint8).cpu()
    semantic_labels[~valid_mask] = 0
    return semantic_labels.numpy()



def process_dataset(
    data_dir: Path,
    model: torch.nn.Module,
    image_resize_size: Tuple[int, int],
    batch_size: int,
    device: torch.device,

):
    trajectory_dirs = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_dir() and (path / "rgb").is_dir()
    )

    total_images = 0
    for trajectory_dir in trajectory_dirs:
        rgb_paths = sorted(
            path
            for path in (trajectory_dir / "rgb").iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

        semantic_dir = trajectory_dir / "semantic"
        if semantic_dir.exists():
            shutil.rmtree(semantic_dir)
        # recreate a new empty folder
        semantic_dir.mkdir()

        for start in range(0, len(rgb_paths), batch_size):
            batch_paths = rgb_paths[start : start + batch_size]
            batch_labels = predict_semantic(model, batch_paths, image_resize_size, device)

            for rgb_path, semantic_labels in zip(batch_paths, batch_labels):
                Image.fromarray(semantic_labels).save(semantic_dir / f"{rgb_path.stem}.png")

        total_images += len(rgb_paths)

    print(f"num_trajectories: {len(trajectory_dirs)}, num_semantic images: {total_images}")
    return total_images


def main(args: argparse.Namespace) -> None:
    # use config file 
    with args.config.open("r", encoding="utf-8-sig") as config_file:
        config = yaml.safe_load(config_file)
    image_resize_size = tuple(config["image_size"])
    semantic_config = config["semantic"]
    batch_size = semantic_config.get("batch_size")
    backbone_path = (PROJECT_DIR / semantic_config["backbone_path"]).resolve()
    pmt_path = (PROJECT_DIR / semantic_config["pmt_path"]).resolve()

    if any(size <= 0 or size % 16 != 0 for size in image_resize_size):
        raise ValueError("image_size must be positive and a multiple of 16.")

    if args.device == "auto":
        gpu_ids = config.get("gpu_ids") or [0]
        device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    with args.data_config.open("r", encoding="utf-8-sig") as f:
        data_config = yaml.safe_load(f)

    model = load_model(backbone_path, pmt_path, image_resize_size, device)

    for dataset_name, dataset_config in data_config.items():
        # only process datasets that have a "data_folder" key
        if "data_folder" not in dataset_config:
            continue

        data_dir = Path(dataset_config["data_folder"]).resolve()
        process_dataset(
            data_dir,
            model,
            image_resize_size,
            batch_size,
            device,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-config",
        type=Path,
        default=DEFAULT_DATA_CONFIG,
        help="data directory configuration file,default: data_config.yaml",
    )
    parser.add_argument(
        "--config", "-c", type=Path, default=DEFAULT_CONFIG,
        help="read image_size, gpu_ids, semantic.backbone_path, semantic.pmt_path and batch size",
    )
    parser.add_argument(
        "--device", default="auto", help="auto、cpu、cuda or cuda:0",
    )
    main(parser.parse_args())
