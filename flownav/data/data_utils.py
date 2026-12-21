import numpy as np
import os
from PIL import Image, ImageOps
from typing import Tuple

import torch
from torchvision import transforms
import torchvision.transforms.functional as TF
import io
from typing import Union

VISUALIZATION_IMAGE_SIZE = (160, 120)
IMAGE_ASPECT_RATIO = (
    4 / 3
)  # all images are centered cropped to a 4:3 aspect ratio in training



def get_data_path(data_folder: str, f: str, time: int, data_type: str):
    data_ext = {
        "rgb": ".jpg",
        "depth": ".png",
        "semantic": ".png",
        # add more data types here
    }
    return os.path.join(data_folder, f, data_type, f"{str(time)}{data_ext[data_type]}")


def yaw_rotmat(yaw: float) -> np.ndarray:
    return np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
    )


def to_local_coords(
    positions: np.ndarray,
    rotation_6d: np.ndarray,
    curr_pos: np.ndarray,
    curr_rotation_6d: np.ndarray,
):
    """
    Convert positions to local coordinates

    Args:
        positions (np.ndarray): positions to convert
        rotation_6d (np.ndarray): rotations of the positions (6D)
        curr_pos (np.ndarray): current position
        curr_rotation_6d (np.ndarray): current rotation (6D)
    Returns:
        np.ndarray: positions in local coordinates and relative rotations (6D)
    """
    x_axis = curr_rotation_6d[:3]
    y_axis = curr_rotation_6d[3:]
    z_axis = np.cross(x_axis, y_axis)

    # get the rotation matrix from the 6D representation
    rotmat = np.stack([x_axis, y_axis, z_axis], axis=1)

    # the rotation matrix of all frames to be converted
    x_axis = rotation_6d[:, :3]
    y_axis = rotation_6d[:, 3:]
    z_axis = np.cross(x_axis, y_axis)

    rotations = np.stack([x_axis, y_axis, z_axis], axis=-1)  # (N, 3, 3)

    # Translate to the current origin
    # then convert the coordinate direction
    waypoints = (positions - curr_pos).dot(rotmat)

    # relative to the current frame's pose
    relative_rotations = rotmat.T @ rotations

    # convert to 6d presentation by taking the first two columns
    relative_rotation_6d = np.concatenate(
        [
            relative_rotations[:, :, 0],
            relative_rotations[:, :, 1],
        ],
        axis=-1,
    )

    return waypoints, relative_rotation_6d


def calculate_deltas(waypoints: torch.Tensor) -> torch.Tensor:
    """
    Calculate deltas between waypoints

    Args:
        waypoints (torch.Tensor): waypoints
    Returns:
        torch.Tensor: deltas
    """
    num_params = waypoints.shape[1]
    origin = torch.zeros(1, num_params)
    prev_waypoints = torch.concat((origin, waypoints[:-1]), axis=0)
    deltas = waypoints - prev_waypoints
    if num_params > 2:
        return calculate_sin_cos(deltas)
    return deltas


def calculate_sin_cos(waypoints: torch.Tensor) -> torch.Tensor:
    """
    Calculate sin and cos of the angle

    Args:
        waypoints (torch.Tensor): waypoints
    Returns:
        torch.Tensor: waypoints with sin and cos of the angle
    """
    assert waypoints.shape[1] == 3
    angle_repr = torch.zeros_like(waypoints[:, :2])
    angle_repr[:, 0] = torch.cos(waypoints[:, 2])
    angle_repr[:, 1] = torch.sin(waypoints[:, 2])
    return torch.concat((waypoints[:, :2], angle_repr), axis=1)


def transform_images(
    img: Image.Image, transform: transforms, image_resize_size: Tuple[int, int], aspect_ratio: float = IMAGE_ASPECT_RATIO
):
    w, h = img.size
    if w > h:
        img = TF.center_crop(img, (h, int(h * aspect_ratio)))  # crop to the right ratio
    else:
        img = TF.center_crop(img, (int(w / aspect_ratio), w))
    viz_img = img.resize(VISUALIZATION_IMAGE_SIZE)
    viz_img = TF.to_tensor(viz_img)
    img = img.resize(image_resize_size)
    transf_img = transform(img)
    return viz_img, transf_img


def _padded_image(img, image_resize_size, data_type):
    if data_type == "rgb":
        img = img.convert("RGB")
        method = Image.Resampling.LANCZOS
    else:  # depth
        img = img.convert("F")
        method = Image.Resampling.NEAREST

    # resize without changing aspect ratio
    img = ImageOps.contain(img, tuple(image_resize_size), method=method)

    # pad the remaining width and height
    # keep the centering rule
    dw = image_resize_size[0] - img.width
    dh = image_resize_size[1] - img.height
    padding = [dw // 2, dh // 2, dw - dw // 2, dh - dh // 2]
    return TF.pad(img, padding, fill=0), padding


def load_rgb_target(path: io.BytesIO, image_size: Tuple[int, int]):
    """Return unnormalized RGB and a mask based on padding, including real black pixels."""
    with Image.open(path) as img:
        padded, (left, top, right, bottom) = _padded_image(img, image_size, "rgb")
        rgb = TF.to_tensor(padded)
    width, height = image_size
    valid = torch.zeros((1, height, width), dtype=torch.bool)
    valid[:, top:height - bottom, left:width - right] = True
    return rgb, valid


def resize_and_pad(img, image_resize_size, data_type="rgb"):
    img, _ = _padded_image(img, image_resize_size, data_type)

    if data_type == "rgb":
        return TF.to_tensor(img)
    elif data_type == "depth":
        depth = TF.pil_to_tensor(img).float() / 1000.0
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 100.0)
        log_depth = torch.log1p(depth)
        # channel 1
        far_depth = log_depth / np.log(101.0)
        # channel 2
        mid_depth = (log_depth / np.log(10.0)).clamp(0.0, 1.0)
        # channel 3 :(L-Lmin)/(Lmax-Lmin)
        min_log = log_depth.min()
        max_log = log_depth.max()
        relative_depth = (
            (log_depth - min_log)
            / (max_log - min_log).clamp_min(1e-6)
        )
        if len(depth.shape) == 3:
            return torch.cat([far_depth, mid_depth, relative_depth], dim=0)
        else:
            raise ValueError(f"Depth image has unexpected shape: {depth.shape}")


def img_path_to_data(path: Union[str, io.BytesIO], image_resize_size: Tuple[int, int], data_type: str) -> torch.Tensor:
    """
    Load an image from a path and transform it
    Args:
        path (str): path to the image
        image_resize_size (Tuple[int, int])
    Returns:
        torch.Tensor: resized image as tensor
    """
    # semantic images are already resized and padded, don't need to do that again
    with Image.open(path) as img:
        if data_type == "semantic":
            semantic = np.array(img, dtype=np.int64)
            return torch.from_numpy(semantic)

        return resize_and_pad(img, image_resize_size, data_type)
 


