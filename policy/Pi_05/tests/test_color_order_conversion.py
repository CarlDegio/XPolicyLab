"""Validate raw episode metadata before allocating a LeRobot output directory."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

POLICY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POLICY / "openpi/src"))
spec = importlib.util.spec_from_file_location("process_color_order", POLICY / "openpi/scripts/process_color_order.py")
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


class ConversionTests(unittest.TestCase):
    def make_episode(self, path, *, order="RBG", colors=None, frames=101):
        with h5py.File(path, "w") as episode:
            episode["additional_info/task_goal"] = json.dumps({
                "order_id": order, "target_order": colors or ["red", "blue", "green"],
                "scene_seed": 7, "reference_frame": "world_x_increasing",
            })
            episode["state/left_arm_joint_states"] = np.zeros((frames, 6))
            episode.create_dataset("instructions", data=["Arrange red, blue, green."], dtype=h5py.string_dtype())
            for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                episode[f"vision/{camera}/colors"] = np.zeros((frames, 2), dtype=np.uint8)

    def test_reads_order_seed_and_lengths_from_goal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode_0.hdf5"
            self.make_episode(path)
            row = converter.inspect_episode(path)
            self.assertEqual((row["order"], row["scene_seed"], row["length"]), ("RBG", 7, 101))

    def test_uses_this_episode_first_saved_instruction_without_random_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode_0.hdf5"
            self.make_episode(path)
            instructions = ["Arrange red, blue, green.", "Place red before blue before green."]
            with h5py.File(path, "a") as episode:
                del episode["instructions"]
                episode["instructions"] = json.dumps(instructions)
            for _ in range(3):
                self.assertEqual(converter.inspect_episode(path)["instruction"], instructions[0])

    def test_inconsistent_goal_or_camera_lengths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode_0.hdf5"
            self.make_episode(path, colors=["red", "green", "blue"])
            with self.assertRaisesRegex(ValueError, "Contradictory"):
                converter.inspect_episode(path)
            self.make_episode(path)
            with h5py.File(path, "a") as episode:
                del episode["vision/cam_head/colors"]
                episode["vision/cam_head/colors"] = np.zeros((10, 2), dtype=np.uint8)
            with self.assertRaisesRegex(ValueError, "Frame count"):
                converter.inspect_episode(path)


if __name__ == "__main__":
    unittest.main()
