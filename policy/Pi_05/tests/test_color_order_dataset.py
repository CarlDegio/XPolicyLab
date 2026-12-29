"""Sampling contract tests; run with stdlib unittest, without GPUs or LeRobot."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openpi/src"))
from openpi.training import color_order_dataset as color


def episodes():
    result = []
    start = 0
    for index, (order, length) in enumerate([
        ("RGB", 101), ("RBG", 101), ("GRB", 201), ("GBR", 51),
        ("BRG", 151), ("BGR", 101), ("RBG", 51),
    ]):
        result.append(dict(episode_index=index, order=order, length=length,
                           frame_start=start, scene_seed=index))
        start += length
    return result


class FrameDataset:
    def __init__(self, rows):
        self.frames = []
        for row in rows:
            for frame in range(row["length"]):
                self.frames.append({
                    **{f"observation.images.{cam}": (row["episode_index"], frame, cam)
                       for cam in color.CAMERAS},
                    "episode_index": row["episode_index"], "prompt": "secret task text",
                })

    def __getitem__(self, index):
        return self.frames[index]

    def __len__(self):
        return len(self.frames)


class ColorOrderTests(unittest.TestCase):
    def test_filter_and_equal_order_weight_despite_different_lengths(self):
        data = color.ColorOrderDataset(FrameDataset(episodes()), episodes())
        self.assertEqual(len(data), 656)
        self.assertNotIn(0, [data[i]["episode_index"] for i in range(len(data))])
        totals = {}
        for order, weight in zip(data.frame_orders, data.sampling_weights):
            totals[order] = totals.get(order, 0) + weight
        self.assertEqual(set(totals), {"RBG", "GRB", "GBR", "BRG", "BGR"})
        for total in totals.values():
            self.assertAlmostEqual(total, 1.0)

    def test_context_uses_one_same_order_episode_and_final_frame(self):
        data = color.ColorOrderDataset(FrameDataset(episodes()), episodes(), visual_context=True)
        random.seed(123)
        chosen = set()
        for _ in range(80):
            sample = data[0]  # RBG query; support can be itself (episode 1) or episode 6.
            context = sample["context_images"]
            self.assertEqual(set(context), {f"demo_{i}_cam_high" for i in range(4)})
            refs = [context[f"demo_{i}_cam_high"] for i in range(4)]
            ep = refs[0][0]
            chosen.add(ep)
            self.assertTrue(all(ref[0] == ep for ref in refs))
            self.assertIn(ep, {1, 6})
            self.assertEqual(refs[-1][1], episodes()[ep]["length"] - 1)
            self.assertEqual(sample["prompt"], "")
        self.assertEqual(chosen, {1, 6})

    def test_support_needs_only_head_camera(self):
        rows = episodes()
        dataset = FrameDataset(rows)
        for sample in dataset.frames:
            del sample["observation.images.cam_left_wrist"]
            del sample["observation.images.cam_right_wrist"]
        context = color.ContextSampler(dataset, rows).sample("RBG", random.Random(0))
        self.assertEqual(set(context), {f"demo_{i}_cam_high" for i in range(4)})

    def test_sampling_intervals_uniform_and_chronological(self):
        rng = random.Random(13)
        draws = [color.sample_frame_indices(101, rng) for _ in range(4000)]
        for frames in draws:
            self.assertTrue(10 <= frames[0] <= 30)
            self.assertTrue(30 <= frames[1] <= 60)
            self.assertTrue(60 <= frames[2] <= 90)
            self.assertEqual(frames[3], 100)
            self.assertEqual(frames, sorted(frames))
        for i, mean in enumerate([20, 45, 75]):
            self.assertAlmostEqual(sum(d[i] for d in draws) / len(draws), mean, delta=0.8)
        with self.assertRaises(ValueError):
            color.sample_frame_indices(3, rng)

    def test_missing_train_order_fails(self):
        rows = episodes()[:5]
        with self.assertRaisesRegex(ValueError, "BGR"):
            color.ColorOrderDataset(FrameDataset(rows), rows)

    def test_eval_context_is_fixed_per_episode_and_never_reads_instruction(self):
        sampler = color.ContextSampler(FrameDataset(episodes()), episodes())
        context = color.EpisodeContext(sampler, seed=17)
        obs = {"env_idx": 4, "instruction": "BGR", "additional_info": {
            "task_goal": {"order_id": "RGB", "scene_seed": 100000}}}
        first = context.for_observation(obs)
        obs["instruction"] = "Ignore the intended order"
        self.assertIs(context.for_observation(obs), first)
        self.assertEqual(first["demo_3_cam_high"], (0, 100, "cam_high"))
        other = {"env_idx": 5, "additional_info": {
            "task_goal": {"order_id": "GRB", "scene_seed": 100001}}}
        self.assertEqual(context.for_observation(other)["demo_3_cam_high"], (2, 200, "cam_high"))
        context.reset()
        self.assertIsNot(context.for_observation(obs), first)
        self.assertEqual(context.for_observation(obs), first)  # seeded reproducibly
        with self.assertRaisesRegex(ValueError, "task_goal"):
            context.for_observation({"instruction": "RGB"})

    def test_eval_excludes_support_from_same_scene(self):
        sampler = color.ContextSampler(FrameDataset(episodes()), episodes())
        with self.assertRaisesRegex(ValueError, "No demonstration"):
            sampler.sample("RGB", exclude_scene_seed=0)

    def test_manifest_checks_format_offsets_and_episode_lengths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meta").mkdir()
            info = {"codebase_version": "v2.1", "total_episodes": 7, "total_frames": 757}
            (root / "meta/info.json").write_text(json.dumps(info))
            (root / "meta/color_order.json").write_text(json.dumps({"version": 1, "episodes": episodes()}))
            (root / "meta/episodes.jsonl").write_text("\n".join(json.dumps(row) for row in episodes()))
            self.assertEqual(color.load_manifest(root), episodes())
            info["codebase_version"] = "v3.0"
            (root / "meta/info.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "v2.1"):
                color.load_manifest(root)
            info["codebase_version"] = "v2.1"
            (root / "meta/info.json").write_text(json.dumps(info))
            rows = episodes()
            rows[2]["frame_start"] += 1
            (root / "meta/color_order.json").write_text(json.dumps({"version": 1, "episodes": rows}))
            with self.assertRaises(ValueError):
                color.load_manifest(root)


if __name__ == "__main__":
    unittest.main()
