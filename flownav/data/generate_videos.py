"""Generate aligned RGB, depth and semantic preview videos with English legends.

Input: dataset/trajectory/{rgb,depth,semantic}/numbered images.
Semantic IDs: 0 is padding; 1..133 are the PMT deployment classes.
Output: preview.mp4 in each trajectory directory, overwritten on each run.
Only the preview is resized; source images and labels are never modified.
"""

import argparse
import colorsys
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import yaml

DEFAULT_DATA_CONFIG = Path(__file__).with_name("data_config.yaml")

# PMT configs/categories.json, ordered by train_id and shifted by one for PNGs.
CLASS_NAMES = (
    "Padding", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush", "banner",
    "blanket", "bridge", "cardboard", "counter", "curtain", "door-stuff",
    "floor-wood", "flower", "fruit", "gravel", "house", "light", "mirror-stuff",
    "net", "pillow", "platform", "playingfield", "railroad", "river", "road",
    "roof", "sand", "sea", "shelf", "snow", "stairs", "tent", "towel",
    "wall-brick", "wall-stone", "wall-tile", "wall-wood", "water-other",
    "window-blind", "window-other", "tree-merged", "fence-merged",
    "ceiling-merged", "sky-other-merged", "cabinet-merged", "table-merged",
    "floor-other-merged", "pavement-merged", "mountain-merged", "grass-merged",
    "dirt-merged", "paper-merged", "food-other-merged", "building-other-merged",
    "rock-merged", "wall-other-merged", "rug-merged",
)


def colorize_depth(depth: np.ndarray, depth_max: float) -> np.ndarray:
    """Map positive finite depth to a fixed color range; invalid depth is black."""
    valid = np.isfinite(depth) & (depth > 0)
    values = (np.clip(np.where(valid, depth, 0) / depth_max, 0, 1) * 255).astype(np.uint8)
    colors = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)
    colors[~valid] = 0
    return cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)


def depth_display_units(data_dir: Path, dataset_config: dict) -> tuple[float, str]:
    """Use explicit display units, or metadata from the existing sample export."""
    scale, unit = 1.0, "raw units"
    metadata_path = data_dir.parent / "source_metadata" / f"{data_dir.name}.json"
    if metadata_path.is_file():
        with metadata_path.open(encoding="utf-8-sig") as f:
            metadata = json.load(f)
        # In this sample export, metric_depth=True means uint16 millimeters.
        if metadata.get("metric_depth"):
            scale, unit = 0.001, "m"
    scale = float(dataset_config.get("depth_scale", scale))
    unit = dataset_config.get("depth_unit", unit)
    return scale, unit


def draw_annotations(
    images: list[np.ndarray],
    labels: np.ndarray,
    palette: np.ndarray,
    depth_max: float,
    depth_scale: float,
    depth_unit: str,
    legend_count: int,
    frame_name: str,
) -> np.ndarray:
    """Add panel titles, a fixed depth colorbar and the current frame's classes."""
    height, panel_width = images[0].shape[:2]
    width = panel_width * 3
    columns = max(1, width // 280)
    rows = (legend_count + columns - 1) // columns
    header_height = 40
    footer_height = 140 + rows * 26
    total_height = header_height + height + footer_height
    canvas = np.full(
        (total_height + total_height % 2, width + width % 2, 3), 24, dtype=np.uint8
    )

    def text(value, x, y, scale=0.5):
        cv2.putText(
            canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            scale, (235, 235, 235), 1, cv2.LINE_AA,
        )

    for index, (image, title) in enumerate(zip(images, ("RGB", "Depth", "Semantic"))):
        left = index * panel_width
        canvas[header_height:header_height + height, left:left + panel_width] = image
        text(f"{title} | frame {frame_name}", left + 12, 26, 0.6)

    footer_top = header_height + height
    text(f"Depth [{depth_unit}]", 16, footer_top + 24, 0.55)
    bar_left, bar_top = 24, footer_top + 38
    bar_width = min(640, width - 48)
    gradient = np.arange(256, dtype=np.uint8)[None, :]
    bar = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
    bar = cv2.cvtColor(bar, cv2.COLOR_BGR2RGB)
    bar = cv2.resize(bar, (bar_width, 18), interpolation=cv2.INTER_NEAREST)
    canvas[bar_top:bar_top + 18, bar_left:bar_left + bar_width] = bar
    for fraction in np.linspace(0, 1, 5):
        x = bar_left + round(fraction * (bar_width - 1))
        cv2.line(canvas, (x, bar_top + 18), (x, bar_top + 23), (235, 235, 235), 1)
        value = f"{fraction * depth_max * depth_scale:g}"
        label_width = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        text(value, max(0, min(x - label_width // 2, width - label_width)), bar_top + 40, 0.45)
    cv2.rectangle(canvas, (24, footer_top + 88), (40, footer_top + 104), (0, 0, 0), -1)
    text("Invalid depth: 0 / non-finite | Values above the scale are clipped", 48, footer_top + 101, 0.45)

    text("Semantic classes in this frame (PNG ID: class name)", 16, footer_top + 128, 0.55)
    for index, label in enumerate(np.unique(labels)):
        x = 16 + (index % columns) * (width // columns)
        y = footer_top + 146 + (index // columns) * 26
        color = tuple(int(value) for value in palette[label])
        cv2.rectangle(canvas, (x, y), (x + 16, y + 16), color, -1)
        text(f"{label}: {CLASS_NAMES[label]}", x + 24, y + 13, 0.45)
    return canvas


def make_frame(
    rgb_path: Path,
    depth_max: float,
    palette: np.ndarray,
    depth_scale: float = 1.0,
    depth_unit: str = "raw units",
    legend_count: int = 133,
) -> np.ndarray:
    """Keep native RGB size and align depth and unpadded semantics for display."""
    trajectory_dir = rgb_path.parent.parent
    with Image.open(rgb_path) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(trajectory_dir / "depth" / f"{rgb_path.stem}.png") as image:
        depth = image.convert("F").resize(
            (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
        )
        depth = colorize_depth(np.array(depth), depth_max)
    with Image.open(trajectory_dir / "semantic" / f"{rgb_path.stem}.png") as image:
        # ID 0 is padding, so the bounding box is independent of RGB colors.
        valid_region = Image.fromarray((np.array(image) != 0).astype(np.uint8))
        image = image.crop(valid_region.getbbox() or (0, 0, *image.size))
        labels = np.array(image.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST))
    semantic = palette[labels]
    return draw_annotations(
        [rgb, depth, semantic], labels, palette, depth_max,
        depth_scale, depth_unit, legend_count, rgb_path.stem,
    )


def generate_videos(
    data_dir: Path,
    fps: float = 10,
    depth_max: float | None = None,
    depth_scale: float = 1.0,
    depth_unit: str = "raw units",
) -> None:
    trajectory_dirs = sorted(
        path for path in data_dir.iterdir()
        if path.is_dir() and (path / "rgb").is_dir()
    )
    if not trajectory_dirs:
        raise FileNotFoundError(f"No trajectory directories containing rgb: {data_dir}")

    # Use one fixed color range across all frames and trajectories in this dataset.
    if depth_max is None:
        depth_max = 1.0
        for trajectory_dir in trajectory_dirs:
            for path in (trajectory_dir / "depth").glob("*.png"):
                with Image.open(path) as image:
                    depth = np.asarray(image)
                    valid = depth[np.isfinite(depth) & (depth > 0)]
                    if valid.size:
                        depth_max = max(depth_max, float(valid.max()))
    print(f"Depth range: 0..{depth_max * depth_scale:g} {depth_unit}; FPS: {fps:g}", flush=True)

    # Keep the existing colors consistent across datasets and runs.
    palette = np.zeros((256, 3), dtype=np.uint8)
    for label in range(1, 134):
        color = colorsys.hsv_to_rgb(((label - 1) * 0.61803398875) % 1, 0.7, 1.0)
        palette[label] = [round(channel * 255) for channel in color]

    for trajectory_dir in trajectory_dirs:
        rgb_paths = sorted(
            (path for path in (trajectory_dir / "rgb").iterdir()
             if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}),
            key=lambda path: int(path.stem),
        )
        if not rgb_paths:
            print(f"Skipping empty trajectory: {trajectory_dir.name}", flush=True)
            continue
        # Reserve a constant legend area even when visible classes change.
        legend_count = 1
        for rgb_path in rgb_paths:
            with Image.open(trajectory_dir / "semantic" / f"{rgb_path.stem}.png") as image:
                legend_count = max(legend_count, len(np.unique(np.array(image))))
        output_path = trajectory_dir / "preview.mp4"
        writer = None
        try:
            for index, rgb_path in enumerate(rgb_paths, start=1):
                frame = make_frame(rgb_path, depth_max, palette, depth_scale, depth_unit, legend_count)
                frame_size = (frame.shape[1], frame.shape[0])
                if writer is None:
                    video_size = frame_size
                    writer = cv2.VideoWriter(
                        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, video_size
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Unable to create video: {output_path}")
                elif frame_size != video_size:
                    raise ValueError(f"Frame size changed within the trajectory: {rgb_path}")
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if index % 100 == 0 or index == len(rgb_paths):
                    print(f"{trajectory_dir.name}: {index}/{len(rgb_paths)}", flush=True)
        finally:
            if writer is not None:
                writer.release()
        print(f"Saved: {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-config",
        type=Path,
        default=DEFAULT_DATA_CONFIG,
        help="Dataset paths and optional depth_scale / depth_unit settings",
    )
    parser.add_argument("--data-dir", "-i", type=Path, help="Process only this dataset directory")
    parser.add_argument(
        "--fps", type=float, default=10,
        help="Playback frame rate, default: 10",
    )
    parser.add_argument(
        "--depth-max", type=float,
        help="Depth color limit in raw PNG units; default: dataset maximum",
    )
    parser.add_argument("--depth-scale", type=float, help="Convert raw depth to displayed units, e.g. 0.001 for mm to m")
    parser.add_argument("--depth-unit", help="Depth colorbar unit label, e.g. m")
    args = parser.parse_args()

    if args.fps <= 0 or (args.depth_max is not None and args.depth_max <= 0):
        parser.error("fps and depth-max must be greater than zero")

    with args.data_config.open("r", encoding="utf-8-sig") as f:
        data_config = yaml.safe_load(f)

    if args.data_dir is not None:
        data_config = {args.data_dir.name: {"data_folder": str(args.data_dir)}}

    for dataset_name, dataset_config in data_config.items():
        if "data_folder" not in dataset_config:
            continue

        data_dir = Path(dataset_config["data_folder"]).resolve()
        depth_scale, depth_unit = depth_display_units(data_dir, dataset_config)
        if args.depth_scale is not None:
            depth_scale = args.depth_scale
        if args.depth_unit is not None:
            depth_unit = args.depth_unit
        if not np.isfinite(depth_scale) or depth_scale <= 0:
            parser.error("depth-scale must be a positive finite number")
        print(f"Generating videos: {dataset_name}", flush=True)

        generate_videos(data_dir, args.fps, args.depth_max, depth_scale, depth_unit)
