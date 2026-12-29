"""LeRobot v2.1 color-order splits and shared train/evaluation context sampling.

No model or LeRobot imports here: metadata and sampling can be checked before
the training environment or full collection is available.
"""
from collections import Counter
import json
import math
from pathlib import Path
import random

ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")
TRAIN_ORDERS = ORDERS[1:]
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
MODEL_CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
CONTEXT_CAMERAS = ("cam_high",)
CONTEXT_MODEL_CAMERAS = ("base_0_rgb",)
CONTEXT_KEYS = tuple(f"demo_{frame}_{cam}" for frame in range(4) for cam in CONTEXT_CAMERAS)
ICL_IMAGE_KEYS = MODEL_CAMERAS + tuple(
    f"demo_{frame}_{cam}" for frame in range(4) for cam in CONTEXT_MODEL_CAMERAS
)


def validate_episodes(episodes):
    if not episodes:
        raise ValueError("Color-order manifest has no episodes.")
    start = 0
    for index, episode in enumerate(episodes):
        if episode["episode_index"] != index or episode["frame_start"] != start:
            raise ValueError(f"Non-contiguous episode/frame index at episode {index}.")
        if episode["order"] not in ORDERS:
            raise ValueError(f"Invalid color order: {episode['order']!r}")
        if not isinstance(episode["length"], int) or episode["length"] < 4:
            raise ValueError(f"Episode {index} needs at least four frames.")
        if not isinstance(episode["scene_seed"], int):
            raise ValueError(f"Episode {index} is missing an integer scene_seed.")
        start += episode["length"]
    return start


def load_manifest(root):
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1":
        raise ValueError("Color-order experiments require LeRobot dataset format v2.1.")
    path = root / "meta/color_order.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}; run scripts/process_color_order.py first.")
    manifest = json.loads(path.read_text())
    if manifest.get("version") != 1:
        raise ValueError("Unsupported color-order manifest version.")
    episodes = manifest["episodes"]
    total = validate_episodes(episodes)
    if total != info["total_frames"] or len(episodes) != info["total_episodes"]:
        raise ValueError("Color-order manifest does not match LeRobot episode/frame counts.")
    metadata = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line]
    if [(e["episode_index"], e["length"]) for e in metadata] != [
        (e["episode_index"], e["length"]) for e in episodes
    ]:
        raise ValueError("Color-order manifest does not match LeRobot episode lengths.")
    return episodes


def sample_frame_indices(length, rng=random):
    """Uniform discrete frames in closed percentage windows of [0, T-1].

    A shared boundary may appear twice. Very short trajectories that have no
    frame inside a window fail explicitly rather than sampling outside it.
    """
    if length < 4:
        raise ValueError("A demonstration needs at least four frames.")
    result = []
    for low, high in ((0.1, 0.3), (0.3, 0.6), (0.6, 0.9)):
        first, last = math.ceil(low * (length - 1)), math.floor(high * (length - 1))
        if first > last:
            raise ValueError(f"Trajectory of {length} frames has an empty sampling interval.")
        result.append(rng.randint(first, last))
    return result + [length - 1]


class ContextSampler:
    def __init__(self, dataset, episodes):
        self.dataset = dataset
        self.by_order = {order: [e for e in episodes if e["order"] == order] for order in ORDERS}

    def sample(self, order, rng=random, *, exclude_scene_seed=None):
        pool = [e for e in self.by_order.get(order, ()) if e["scene_seed"] != exclude_scene_seed]
        if not pool:
            raise ValueError(f"No demonstration available for order {order!r}.")
        episode = rng.choice(pool)  # uniform over trajectories, not over frames
        indices = sample_frame_indices(episode["length"], rng)
        context = {}
        for slot, frame in enumerate(indices):
            sample = self.dataset[episode["frame_start"] + frame]
            for camera in CONTEXT_CAMERAS:
                context[f"demo_{slot}_{camera}"] = sample[f"observation.images.{camera}"]
        return context


class ColorOrderDataset:
    """Only IID query frames and supports are accessible through this wrapper."""
    def __init__(self, dataset, episodes, *, visual_context=False):
        total = validate_episodes(episodes)
        if len(dataset) != total:
            raise ValueError("Dataset frame count differs from the color-order manifest.")
        selected = [e for e in episodes if e["order"] in TRAIN_ORDERS]
        missing = set(TRAIN_ORDERS) - {e["order"] for e in selected}
        if missing:
            raise ValueError(f"Missing training orders: {sorted(missing)}")
        self.dataset = dataset
        self.visual_context = visual_context
        self.context = ContextSampler(dataset, selected)
        self.frame_indices = []
        self.frame_orders = []
        for episode in selected:
            self.frame_indices.extend(range(episode["frame_start"], episode["frame_start"] + episode["length"]))
            self.frame_orders.extend([episode["order"]] * episode["length"])
        counts = Counter(self.frame_orders)
        self.sampling_weights = [1.0 / counts[order] for order in self.frame_orders]

    def __len__(self):
        return len(self.frame_indices)

    def __getitem__(self, index):
        sample = dict(self.dataset[self.frame_indices[index]])
        if self.visual_context:
            sample["context_images"] = self.context.sample(self.frame_orders[index])
            sample["prompt"] = ""
        return sample


class EpisodeContext:
    """One reproducible support per live environment episode, independent of text."""
    def __init__(self, sampler, *, seed=0):
        self.sampler = sampler
        self.seed = seed
        self.cache = {}

    def reset(self):
        self.cache.clear()

    def for_observation(self, observation):
        goal = observation.get("additional_info", {}).get("task_goal", {})
        order, scene_seed = goal.get("order_id"), goal.get("scene_seed")
        if order not in ORDERS or not isinstance(scene_seed, int):
            raise ValueError("ICL evaluation requires task_goal.order_id and integer task_goal.scene_seed metadata.")
        env_idx = observation.get("env_idx", 0)
        episode = (order, scene_seed)
        if env_idx not in self.cache or self.cache[env_idx][0] != episode:
            rng = random.Random(f"{self.seed}:{scene_seed}:{order}")
            images = self.sampler.sample(order, rng, exclude_scene_seed=scene_seed)
            self.cache[env_idx] = (episode, images)
        return self.cache[env_idx][1]
