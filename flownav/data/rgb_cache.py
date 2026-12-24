"""Optional, lossless cache of the two RGB resolutions used by ViNT_Dataset.

After the normal LMDBs exist, run from the repository root:
    python -m flownav.data.rgb_cache --workers 8
The source LMDBs and split lists are never changed. Each trajectory is published
atomically. Until then readers keep using the original JPEGs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import io
from pathlib import Path
import pickle
import shutil
import tempfile

import lmdb
import numpy as np
from PIL import Image
import yaml

from flownav.data.data_utils import _padded_image, get_data_path


def cache_dir(split, name, size, target_size):
    # Invalidate the cache when the source LMDB is rebuilt or sizes change.
    source = Path(split) / f"dataset_{name}.lmdb" / "data.mdb"
    if target_size is None or not source.is_file():
        return None
    stat = source.stat()
    dims = "x".join(map(str, (*size, *target_size)))
    return Path(split) / f"rgb-v1-{dims}-{stat.st_size}-{stat.st_mtime_ns}"


@lru_cache(maxsize=48)
def open_rgb(directory):
    # Lazy per-worker mappings. Never pickle an open mapping into a worker.
    return tuple(np.load(directory / f, mmap_mode="r") for f in ("obs.npy", "future.npy"))


def read_rgb_u8(stream, size):
    """Use the same PIL path on a cache miss, without a float round trip."""
    with Image.open(stream) as image:
        padded, _ = _padded_image(image, size, "rgb")
        return np.asarray(padded).transpose(2, 0, 1)


def build_trajectory(job):
    name, folder, split, trajectory, size, target_size = job
    root = cache_dir(split, name, size, target_size)
    if Path(trajectory).name != trajectory or trajectory in ("", ".", ".."):
        raise ValueError(f"Invalid trajectory name: {trajectory}")
    dest = root / trajectory
    if dest.is_dir():
        return
    root.mkdir(parents=True, exist_ok=True)
    with (Path(folder) / trajectory / "traj_data.pkl").open("rb") as f:
        count = len(pickle.load(f)["position"])
    db = Path(split) / f"dataset_{name}.lmdb"
    tmp = Path(tempfile.mkdtemp(prefix=".building-", dir=root))
    try:
        w, h = size
        tw, th = target_size
        obs = np.lib.format.open_memmap(tmp / "obs.npy", mode="w+", dtype="u1", shape=(count, 3, h, w))
        future = np.lib.format.open_memmap(tmp / "future.npy", mode="w+", dtype="u1", shape=(count, 4, th, tw))
        with lmdb.open(str(db), readonly=True, create=False, max_readers=256) as env, env.begin() as txn:
            for i in range(count):
                key = get_data_path(folder, trajectory, i, "rgb").encode()
                buf = txn.get(key)
                if buf is None:
                    raise KeyError(key)
                with Image.open(io.BytesIO(buf)) as image:
                    # Each size comes directly from the original, never resize 256 to 64.
                    current, _ = _padded_image(image, size, "rgb")
                    target, (l, t, r, b) = _padded_image(image, target_size, "rgb")
                    obs[i] = np.asarray(current).transpose(2, 0, 1)
                    future[i, :3] = np.asarray(target).transpose(2, 0, 1)
                    future[i, 3] = 0
                    future[i, 3, t:th-b, l:tw-r] = 1
        obs.flush()
        future.flush()
        del obs, future
        tmp.rename(dest)
        print("cached", name, trajectory, count, flush=True)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def main():
    from flownav.models.visual_decoder import FutureRGBDecoder
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", default="flownav/config/flownav.yaml")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    size, target = tuple(cfg["image_size"]), FutureRGBDecoder.image_size
    jobs = []
    for name, ds in cfg["datasets"].items():
        for part in ("train", "test"):
            if part not in ds:
                continue
            split = Path(ds[part])
            if cache_dir(split, name, size, target) is None:
                raise FileNotFoundError(f"Build {name}/{part} LMDB first")
            for traj in (split / "traj_names.txt").read_text().splitlines():
                if traj:
                    jobs.append((name, ds["data_folder"], split, traj, size, target))
    # Start small trajectories first so readers can use them as they become ready.
    jobs.sort(key=lambda j: (Path(j[1]) / j[3] / "traj_data.pkl").stat().st_size)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(build_trajectory, jobs))
    print(f"Ready: {len(jobs)} trajectories")


if __name__ == "__main__":
    main()
