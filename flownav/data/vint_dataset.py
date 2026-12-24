import numpy as np
import os
import click
import pickle
import yaml
from typing import Tuple
import tqdm
import io
import lmdb

import torch
from torch.utils.data import Dataset

from flownav.data.rgb_cache import cache_dir, open_rgb, read_rgb_u8
from flownav.data.data_utils import (
    img_path_to_data,
    load_rgb_target,
    get_data_path,
    to_local_coords,
)


MAX_FRAME_STEP_M = 1.0


class ViNT_Dataset(Dataset):
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        waypoint_spacing: int,
        min_dist_cat: int,
        max_dist_cat: int,
        min_action_distance: int,
        max_action_distance: int,
        len_traj_pred: int,
        learn_angle: bool,
        context_size: int,
        context_type: str = "temporal",
        end_slack: int = 0,
        normalize: bool = True,
        future_rgb_size: Tuple[int, int] | None = None,
        compact_rgb: bool = False,
    ):
        # Initialize dataset parameters
        self.data_folder = data_folder
        self.data_split_folder = data_split_folder
        self.dataset_name = dataset_name

        # read trajectory names
        traj_names_file = os.path.join(data_split_folder, "traj_names.txt")
        with open(traj_names_file, "r") as f:
            file_lines = f.read()
            self.traj_names = file_lines.split("\n")
        if "" in self.traj_names:
            self.traj_names.remove("")

        # Initialize traj parameters
        self.image_size = image_size
        self.future_rgb_size = future_rgb_size
        self.compact_rgb = compact_rgb
        self.waypoint_spacing = waypoint_spacing
        self.distance_categories = list(
            range(min_dist_cat, max_dist_cat + 1, self.waypoint_spacing)
        )
        self.min_dist_cat = self.distance_categories[0]
        self.max_dist_cat = self.distance_categories[-1]
        self.len_traj_pred = len_traj_pred
        self.learn_angle = learn_angle
        self.min_action_distance = min_action_distance
        self.max_action_distance = max_action_distance
        self.context_size = context_size
        assert context_type in {
            "temporal",
            "randomized",
            "randomized_temporal",
        }, "context_type must be one of temporal, randomized, randomized_temporal"
        self.context_type = context_type
        self.end_slack = end_slack
        self.normalize = normalize

        # load data/data_config.yaml
        with open(
            os.path.join(os.path.dirname(__file__), "data_config.yaml"), "r"
        ) as f:
            all_data_config = yaml.safe_load(f)
        assert self.dataset_name in all_data_config, (
            f"Dataset {self.dataset_name} not found in data_config.yaml"
        )
        dataset_names = list(all_data_config.keys())
        dataset_names.sort()

        # use this index to retrieve the dataset name from the data_config.yaml
        self.dataset_index = dataset_names.index(self.dataset_name)
        self.data_config = all_data_config[self.dataset_name]
        self.trajectory_cache = {}
        self._load_index()
        self._build_caches()

        if self.learn_angle:
            self.num_action_params = 9
        else:
            self.num_action_params = 3

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_image_cache"] = None
        return state

    def __setstate__(self, state):
        self.__dict__ = state
        self._build_caches()

    def _build_caches(self, use_tqdm: bool = True):
        cache_filename = os.path.join(
            self.data_split_folder,
            f"dataset_{self.dataset_name}.lmdb",
        )
        for traj_name in self.traj_names:  # Load all the trajectories into memory
            self._get_trajectory(traj_name)
        if not os.path.exists(cache_filename):  # Create cache if it doesn't exist
            tqdm_iterator = tqdm.tqdm(
                self.goals_index,
                disable=not use_tqdm,
                dynamic_ncols=True,
                desc=f"Building LMDB cache for {self.dataset_name}",
                colour="cyan",
            )
            with lmdb.open(cache_filename, map_size=2**40) as image_cache:
                with image_cache.begin(write=True) as txn:
                    for traj_name, time in tqdm_iterator:

                        rgb_path = get_data_path(self.data_folder, traj_name, time, data_type="rgb")
                        depth_path = get_data_path(self.data_folder, traj_name, time, data_type="depth")
                        semantic_path = get_data_path(self.data_folder, traj_name, time, data_type="semantic")

                        with open(rgb_path, "rb") as f:
                            txn.put(rgb_path.encode(), f.read())
                        with open(depth_path, "rb") as f:
                            txn.put(depth_path.encode(), f.read())
                        with open(semantic_path, "rb") as f:
                            txn.put(semantic_path.encode(), f.read())


        # Reopen the cache file in read-only mode
        self._image_cache: lmdb.Environment = lmdb.open(
            cache_filename, readonly=True, max_readers=256
        )
        self._rgb_dir = cache_dir(
            self.data_split_folder, self.dataset_name, self.image_size, self.future_rgb_size
        )

    def _build_index(self, use_tqdm: bool = True):
        samples_index = []
        goals_index = []

        for traj_name in tqdm.tqdm(
            self.traj_names, disable=not use_tqdm, dynamic_ncols=True, colour="yellow"
        ):
            traj_data = self._get_trajectory(traj_name)
            traj_len = len(traj_data["position"])

            for goal_time in range(0, traj_len):
                goals_index.append((traj_name, goal_time))

            # Split only at missing poses or large steps between consecutive raw frames.
            pos = traj_data["position"]
            valid = np.isfinite(pos).all(axis=1) & np.isfinite(traj_data["rotation_6d"]).all(axis=1)
            step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
            connected = valid[:-1] & valid[1:] & (step <= MAX_FRAME_STEP_M)
            segment = np.r_[0, np.cumsum(~connected)]

            begin_time = self.context_size * self.waypoint_spacing
            future_span = self.len_traj_pred * self.waypoint_spacing
            end_time = traj_len - self.end_slack - future_span
            for curr_time in range(begin_time, end_time):
                if segment[curr_time - begin_time] != segment[curr_time + future_span]:
                    continue
                max_goal_distance = min(
                    self.max_dist_cat * self.waypoint_spacing, traj_len - curr_time - 1
                )
                samples_index.append((traj_name, curr_time, max_goal_distance))

        return samples_index, goals_index


    def _load_index(self) -> None:
        index_to_data_path = os.path.join(
            self.data_split_folder,
            f"dataset_dist_{self.min_dist_cat}_to_{self.max_dist_cat}_context_{self.context_type}"
            f"_n{self.context_size}_slack_{self.end_slack}"
            f"_horizon_{self.len_traj_pred}_spacing_{self.waypoint_spacing}_step{MAX_FRAME_STEP_M}m.pkl",
        )
        try:
            # load the index_to_data if it already exists (to save time)
            with open(index_to_data_path, "rb") as f:
                self.index_to_data, self.goals_index = pickle.load(f)
        except:
            # if the index_to_data file doesn't exist, create it
            click.echo(
                click.style(f"!! Creating index for {self.dataset_name}", fg="yellow")
            )
            self.index_to_data, self.goals_index = self._build_index()
            with open(index_to_data_path, "wb") as f:
                pickle.dump((self.index_to_data, self.goals_index), f)

    def _image_bytes(self, trajectory_name, time, data_type: str) -> io.BytesIO:
        image_path = get_data_path(self.data_folder, trajectory_name, time, data_type)
        with self._image_cache.begin() as txn:
            image_buffer = txn.get(image_path.encode())
        if image_buffer is None:
            raise FileNotFoundError(f"Image missing from LMDB cache: {image_path}")
        return io.BytesIO(image_buffer)

    def _load_image(self, trajectory_name, time, data_type: str = "rgb"):
        image = self._image_bytes(trajectory_name, time, data_type)
        return img_path_to_data(image, self.image_size, data_type=data_type)

    def _waypoint_times(self, curr_time: int) -> range:
        """Current pose followed by the future action and RGB target indices."""
        end = curr_time + self.len_traj_pred * self.waypoint_spacing + 1
        return range(curr_time, end, self.waypoint_spacing)

    def _compute_actions(self, traj_data, curr_time):
        times = self._waypoint_times(curr_time)
        rotation_6d = traj_data["rotation_6d"][times.start:times.stop:times.step]
        positions = traj_data["position"][times.start:times.stop:times.step]

        if rotation_6d.shape[0] < self.len_traj_pred + 1:
            const_len = self.len_traj_pred + 1 - rotation_6d.shape[0]
            rotation_6d = np.concatenate(
                [rotation_6d, np.repeat(rotation_6d[-1][None], const_len, axis=0)], axis=0
            )
            positions = np.concatenate(
                [positions, np.repeat(positions[-1][None], const_len, axis=0)], axis=0
            )

        assert rotation_6d.shape == (self.len_traj_pred + 1, 6), (
            f"{rotation_6d.shape} and {(self.len_traj_pred + 1, 6)} should be equal"
        )
        assert positions.shape == (self.len_traj_pred + 1, 3), (
            f"{positions.shape} and {(self.len_traj_pred + 1, 3)} should be equal"
        )

        waypoints, relative_rotation_6d = to_local_coords(positions, rotation_6d, positions[0], rotation_6d[0])

        assert waypoints.shape == (self.len_traj_pred + 1, 3), (
            f"{waypoints.shape} and {(self.len_traj_pred + 1, 3)} should be equal"
        )

        assert relative_rotation_6d.shape == (self.len_traj_pred + 1, 6), (
            f"{relative_rotation_6d.shape} and {(self.len_traj_pred + 1, 6)} should be equal"
        )

        if self.learn_angle:
            actions = np.concatenate([waypoints[1:], relative_rotation_6d[1:]], axis=-1)
        else:
            actions = waypoints[1:]

        if self.normalize:
            actions[:, :3] /= self.data_config["metric_waypoint_spacing"] * self.waypoint_spacing

        assert actions.shape == (self.len_traj_pred, self.num_action_params), (
            f"{actions.shape} and {(self.len_traj_pred, self.num_action_params)} should be equal"
        )

        return actions

    def _get_trajectory(self, trajectory_name):
        if trajectory_name in self.trajectory_cache:
            return self.trajectory_cache[trajectory_name]
        else:
            with open(
                os.path.join(self.data_folder, trajectory_name, "traj_data.pkl"), "rb"
            ) as f:
                traj_data = pickle.load(f)
            self.trajectory_cache[trajectory_name] = traj_data
            return traj_data

    def __len__(self) -> int:
        return len(self.index_to_data)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, ...]:
        f_curr, curr_time,_ = self.index_to_data[i]

        # Load images
        context = []
        if self.context_type == "temporal":
            # sample the last self.context_size times from interval [0, curr_time)
            context_times = list(
                range(
                    curr_time + -self.context_size * self.waypoint_spacing,
                    curr_time + 1,
                    self.waypoint_spacing,
                )
            )
            context = [(f_curr, t) for t in context_times]
        else:
            raise ValueError(f"Invalid context type {self.context_type}")

        # Older serialized datasets expect float observations in [0, 1].
        compact = getattr(self, "compact_rgb", False)
        root = getattr(self, "_rgb_dir", None)
        cached = root / f_curr if root is not None else None
        future = None
        if cached is not None and cached.is_dir():
            images, future = open_rgb(cached)
            # NumPy advanced indexing copies only the requested frames.
            obs_rgb = torch.from_numpy(images[context_times])
            if not compact:
                obs_rgb = obs_rgb.float().div_(255)
        elif compact:
            obs_rgb = torch.from_numpy(np.stack([
                read_rgb_u8(self._image_bytes(f, t, "rgb"), self.image_size) for f, t in context
            ]))
        else:
            obs_rgb = torch.stack([self._load_image(f, t, data_type="rgb") for f, t in context], dim=0)
        obs_depth = self._load_image(f_curr, curr_time, data_type="depth")
        obs_semantic = self._load_image(f_curr, curr_time, data_type="semantic")

        # Load other trajectory data
        curr_traj_data = self._get_trajectory(f_curr)
        curr_traj_len = len(curr_traj_data["position"])
        assert curr_time < curr_traj_len, f"{curr_time} and {curr_traj_len}"

        # Compute actions
        actions = self._compute_actions(curr_traj_data, curr_time)

        actions_torch = torch.as_tensor(
            actions.astype(dtype=np.float32), dtype=torch.float32
        )

        sample = (
            obs_rgb,
            torch.as_tensor(obs_depth, dtype=torch.float32),
            torch.as_tensor(obs_semantic, dtype=torch.int64),
            actions_torch,
            torch.as_tensor(self.dataset_index, dtype=torch.int64),
        )
        if self.future_rgb_size is None:
            return sample

        # Keep the future strictly on the supervision side, in waypoint order.
        if future is not None:
            target = torch.from_numpy(future[list(self._waypoint_times(curr_time)[1:])])
            return sample + (target[:, :3].float().div_(255), target[:, 3:].bool())

        targets = [
            load_rgb_target(self._image_bytes(f_curr, t, "rgb"), self.future_rgb_size)
            for t in self._waypoint_times(curr_time)[1:]
        ]
        frames, masks = zip(*targets)
        return sample + (torch.stack(frames), torch.stack(masks))
