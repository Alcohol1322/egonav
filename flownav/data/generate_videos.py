"""逐轨迹生成 RGB | 深度 | 语义检查视频，保持各图原有尺寸。

输入：数据集/轨迹/{rgb,depth,semantic}/数字编号图片。
语义 PNG 应已是 256×256 类别图：0 为补边，1～133 为类别。
输出：每条轨迹目录中的 preview.mp4；再次运行会覆盖。
"""

import argparse
import colorsys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def colorize_depth(depth: np.ndarray, depth_max: float) -> np.ndarray:
    """用固定范围映射深度颜色，0 深度显示为黑色。"""
    values = (np.clip(depth / depth_max, 0, 1) * 255).astype(np.uint8)
    colors = cv2.applyColorMap(values, cv2.COLORMAP_TURBO)
    colors[depth <= 0] = 0
    return cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)


def make_frame(rgb_path: Path, depth_max: float, palette: np.ndarray) -> np.ndarray:
    """读取同编号的三种图，按原尺寸从左到右、顶部对齐拼接。"""
    trajectory_dir = rgb_path.parent.parent
    with Image.open(rgb_path) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(trajectory_dir / "depth" / f"{rgb_path.stem}.png") as image:
        depth = colorize_depth(np.array(image, dtype=np.float32), depth_max)
    with Image.open(trajectory_dir / "semantic" / f"{rgb_path.stem}.png") as image:
        semantic = palette[np.array(image)]

    images = [rgb, depth, semantic]
    height = max(image.shape[0] for image in images)
    width = sum(image.shape[1] for image in images)
    # 编码需要偶数尺寸，必要时仅在画布右侧或底部多补 1 像素。
    canvas = np.zeros((height + height % 2, width + width % 2, 3), dtype=np.uint8)
    left = 0
    for image in images:
        h, w = image.shape[:2]
        canvas[:h, left : left + w] = image
        left += w
    return canvas


def generate_videos(data_dir: Path, fps: float = 10, depth_max: float | None = None) -> None:
    trajectory_dirs = sorted(
        path for path in data_dir.iterdir()
        if path.is_dir() and (path / "rgb").is_dir()
    )
    if not trajectory_dirs:
        raise FileNotFoundError(f"没有找到包含 rgb 文件夹的轨迹：{data_dir}")

    # 自动模式扫描数据集的深度最大值，所有帧、所有轨迹共用同一个色标。
    if depth_max is None:
        depth_max = 1.0
        for trajectory_dir in trajectory_dirs:
            for path in (trajectory_dir / "depth").glob("*.png"):
                with Image.open(path) as image:
                    depth_max = max(depth_max, float(np.asarray(image).max()))
    print(f"深度显示范围：0～{depth_max:g}（PNG 原始数值），播放帧率：{fps:g}", flush=True)

    # 0 保持黑色；1～133 使用固定颜色。颜色只用于视频，不改语义 PNG。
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
            print(f"跳过空轨迹：{trajectory_dir.name}", flush=True)
            continue
        output_path = trajectory_dir / "preview.mp4"
        writer = None
        try:
            for index, rgb_path in enumerate(rgb_paths, start=1):
                frame = make_frame(rgb_path, depth_max, palette)
                frame_size = (frame.shape[1], frame.shape[0])
                if writer is None:
                    video_size = frame_size
                    writer = cv2.VideoWriter(
                        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, video_size
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"无法创建视频：{output_path}")
                elif frame_size != video_size:
                    raise ValueError(f"同一视频的画布尺寸发生变化：{rgb_path}")
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if index % 100 == 0 or index == len(rgb_paths):
                    print(f"{trajectory_dir.name}：{index}/{len(rgb_paths)}", flush=True)
        finally:
            if writer is not None:
                writer.release()
        print(f"已保存：{output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "-i", type=Path, required=True, help="包含多条轨迹的数据集目录")
    parser.add_argument("--fps", type=float, default=10, help="按数字编号逐帧播放的帧率，默认 10")
    parser.add_argument("--depth-max", type=float, help="深度色标上限，单位为 PNG 原始数值；默认自动扫描")
    args = parser.parse_args()
    if args.fps <= 0 or (args.depth_max is not None and args.depth_max <= 0):
        parser.error("fps 和 depth-max 必须大于 0")
    generate_videos(args.data_dir, args.fps, args.depth_max)
