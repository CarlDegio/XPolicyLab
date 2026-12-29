"""Synthetic HDF5 -> real LeRobot v2.1 -> OpenPI integration, CPU only."""
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
from lerobot.datasets import lerobot_dataset
import numpy as np

from XPolicyLab.utils.process_data import encode_image_bit
from openpi.training import config, data_loader
from openpi.training.color_order_dataset import load_manifest


def test_real_conversion_filter_context_and_dataloader(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[4]
    raw = tmp_path / "raw"
    raw.mkdir()
    orders = ["RGB", "RBG", "GRB", "GBR", "BRG", "BGR"]
    colors = {"R": "red", "G": "green", "B": "blue"}
    for index, order in enumerate(orders):
        with h5py.File(raw / f"episode_{index}.hdf5", "w") as episode:
            episode["additional_info/task_goal"] = json.dumps({
                "order_id": order, "target_order": [colors[c] for c in order],
                "scene_seed": index, "reference_frame": "world_x_increasing",
            })
            episode["instructions"] = json.dumps([
                f"Arrange {' '.join(colors[c] for c in order)}.",
                f"Alternative wording for {order}.",
            ])
            state_value = 1000 if index == 0 else index
            for side in ("left", "right"):
                episode[f"state/{side}_arm_joint_states"] = np.full((11, 6), state_value, dtype=np.float32)
                episode[f"state/{side}_ee_joint_states"] = np.zeros((11, 1), dtype=np.float32)
            for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                bits = episode.create_dataset(f"vision/{camera}/colors", (11,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                for frame in range(11):
                    image = np.full((16, 24, 3), [210, frame * 10, index * 10], dtype=np.uint8)
                    bits[frame] = np.frombuffer(encode_image_bit(image), dtype=np.uint8)
    cache = tmp_path / "explicit_local_root"
    unused_cache = tmp_path / "unused_default_root"
    command = [sys.executable, str(root / "XPolicyLab/policy/Pi_05/openpi/scripts/process_color_order.py"),
               "--raw-dir", str(raw), "--repo-id", "fixture", "--output-dir", str(cache / "fixture")]
    env = dict(os.environ, HF_LEROBOT_HOME=str(unused_cache))
    converted = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    assert converted.returncode == 0, converted.stderr
    assert not unused_cache.exists()
    manifest = load_manifest(cache / "fixture")
    assert len(manifest) == 6
    assert [row["instruction"] for row in manifest] == [
        f"Arrange {' '.join(colors[c] for c in order)}." for order in orders
    ]
    # Re-running conversion must not destroy existing data.
    retry = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    assert retry.returncode != 0
    assert "Refusing to overwrite" in retry.stderr

    monkeypatch.setattr(lerobot_dataset, "HF_LEROBOT_HOME", cache)
    for name in ("pi05_color_order_language", "pi05_color_order_icl"):
        cfg = config.get_config(name)
        factory = dataclasses.replace(cfg.data, repo_id="fixture")
        data_cfg = factory.create(tmp_path / "assets", cfg.model)
        dataset = data_loader.create_torch_dataset(data_cfg, 50, cfg.model)
        assert len(dataset) == 55
        values = [np.asarray(dataset[i]["observation.state"])[0] for i in range(len(dataset))]
        assert set(values) == {1, 2, 3, 4, 5}  # RGB=1000 must be excluded, including for stats.
        sample = dataset[0]
        if name.endswith("icl"):
            assert set(sample["context_images"]) == {f"demo_{i}_cam_high" for i in range(4)}
            assert sample["prompt"] == ""
        else:
            assert sample["prompt"] == "Arrange red blue green."
        assert tuple(sample["action"].shape) == (50, 14)
        assert sample["observation.images.cam_high"][0, 112, 112] > sample["observation.images.cam_high"][2, 112, 112]
        loader = data_loader.create_torch_data_loader(
            data_cfg, cfg.model, 50, 2, skip_norm_stats=True, num_batches=1, num_workers=0, seed=4,
        )
        obs, actions = next(iter(loader))
        assert actions.shape == (2, 50, 32)
        assert obs.tokenized_prompt.shape == (2, 256)
        assert len(obs.images) == (7 if name.endswith("icl") else 3)

        spec = importlib.util.spec_from_file_location(
            "color_order_norm_stats", root / "XPolicyLab/policy/Pi_05/openpi/scripts/compute_norm_stats.py",
        )
        norm_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(norm_module)
        norm_loader, _ = norm_module.create_torch_dataloader(data_cfg, 50, 2, cfg.model, num_workers=0)
        states = np.concatenate([np.asarray(batch["state"]) for batch in norm_loader])
        assert states.max() == 5  # Statistics pipeline must also never see RGB=1000.
