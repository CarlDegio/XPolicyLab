"""Convert collected color-order HDF5 episodes to strict LeRobot v2.1.

All orders are stored, with RGB accessible only as evaluation context. Training
and normalization filter by the manifest, never by language/task_index.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import h5py
import numpy as np
from openpi.training.color_order_dataset import CAMERAS, ORDERS, load_manifest, sample_frame_indices


def inspect_episode(path):
    with h5py.File(path, "r") as episode:
        goal = json.loads(episode["additional_info/task_goal"].asstr()[()])
        order = goal["order_id"]
        if order not in ORDERS:
            raise ValueError(f"Invalid order in {path}: {order}")
        colors = {"R": "red", "G": "green", "B": "blue"}
        if goal.get("target_order") != [colors[c] for c in order]:
            raise ValueError(f"Contradictory target_order in {path}")
        if goal.get("reference_frame") != "world_x_increasing":
            raise ValueError(f"Unknown reference_frame in {path}")
        length = len(episode["state/left_arm_joint_states"])
        sample_frame_indices(length)  # fail before creating an incomplete output
        instructions = np.asarray(episode["instructions"].asstr()[()]).reshape(-1).tolist()
        if not instructions or any(not isinstance(s, str) or not s.strip() for s in instructions):
            raise ValueError(f"Missing instruction text in {path}")
        for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            if len(episode[f"vision/{camera}/colors"]) != length:
                raise ValueError(f"Frame count mismatch for {camera} in {path}")
        return dict(order=order, length=length, scene_seed=int(goal["scene_seed"]), source=str(path.resolve()))


def main():
    from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, HF_LEROBOT_HOME, LeRobotDataset
    from openpi_client import image_tools
    from XPolicyLab.utils.process_data import get_robot_action_dim_info
    from process_data import load_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default="color_order-aloha_agilex-joint-v21")
    parser.add_argument("--env-cfg-type", default="aloha_agilex")
    parser.add_argument("--fps", type=int, default=50, help="Nominal LeRobot timestamp rate, matching the existing converter; no resampling.")
    args = parser.parse_args()
    if CODEBASE_VERSION != "v2.1":
        raise RuntimeError("Use the pinned lerobot==0.3.3 environment; this converter requires v2.1.")
    if args.fps <= 0:
        raise ValueError("fps must be positive.")
    output = HF_LEROBOT_HOME / args.repo_id
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new --repo-id.")
    files = sorted(args.raw_dir.glob("episode_*.hdf5")) or sorted(args.raw_dir.glob("data/episode_*.hdf5"))
    if not files:
        raise ValueError(f"No episode_*.hdf5 files under {args.raw_dir}")
    rows, start = [], 0
    for index, path in enumerate(files):
        row = dict(inspect_episode(path), episode_index=index, frame_start=start)
        rows.append(row)
        start += row["length"]
    counts = Counter(row["order"] for row in rows)
    print(f"Episodes by order: {dict(counts)}; training trajectories: {sum(v for k, v in counts.items() if k != 'RGB')}")
    dims = get_robot_action_dim_info(args.env_cfg_type)
    if dims["arm_dim"] != [6, 6] or dims["ee_dim"] != [1, 1]:
        raise ValueError("These presets require the dual-arm Aloha 14-dimensional joint state.")
    motors = [f"joint_{i}" for i in range(sum(dims["arm_dim"]) + sum(dims["ee_dim"]))]
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(motors),), "names": motors},
        "action": {"dtype": "float32", "shape": (len(motors),), "names": motors},
        **{f"observation.images.{cam}": {"dtype": "image", "shape": (3, 224, 224),
            "names": ["channels", "height", "width"]} for cam in CAMERAS},
    }
    dataset = LeRobotDataset.create(repo_id=args.repo_id, robot_type=args.env_cfg_type,
                                   fps=args.fps, features=features, use_videos=False)
    for path, row in zip(files, rows, strict=True):
        data = load_data(path)
        if data["state"].shape != (row["length"], len(motors)) or not np.isfinite(data["state"]).all():
            raise ValueError(f"Invalid states in {path}")
        # Avoid episode_index % num_templates: balanced collection cycles six
        # orders, so that would tie each order to exactly one language template.
        rng = random.Random(f"instruction:{row['scene_seed']}:{row['episode_index']}")
        instruction = rng.choice(data["instructions"])
        for frame in range(row["length"]):
            dataset.add_frame({
                "observation.state": data["state"][frame], "action": data["action"][frame],
                **{f"observation.images.{cam}": image_tools.resize_with_pad(data["images"][cam][frame], 224, 224)
                   for cam in CAMERAS},
            }, task=instruction)
        dataset.save_episode()
        print(f"Converted {path.name}: {row['order']}, {row['length']} frames")
    (output / "meta/color_order.json").write_text(json.dumps({"version": 1, "episodes": rows}, indent=2) + "\n")
    load_manifest(output)
    print(f"Validated LeRobot v2.1 dataset: {output}")


if __name__ == "__main__":
    main()
