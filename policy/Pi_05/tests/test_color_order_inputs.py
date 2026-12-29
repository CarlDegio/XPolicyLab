"""CPU integration tests for OpenPI inputs; requires the pi05 environment."""
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from openpi import transforms
from openpi.models import model, pi0
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies.color_order_policy import ColorOrderInputs
from openpi.training import config
from openpi.training.color_order_dataset import CAMERAS, CONTEXT_KEYS, ICL_IMAGE_KEYS


def observation():
    return {
        "state": np.linspace(-1, 1, 14, dtype=np.float32),
        "images": {cam: np.zeros((3, 224, 224), dtype=np.uint8) for cam in CAMERAS},
        "context_images": {key: np.full((3, 224, 224), index + 1, dtype=np.uint8)
                           for index, key in enumerate(CONTEXT_KEYS)},
        "prompt": "This task text must not reach the ICL model.",
    }


def test_icl_preserves_current_cameras_and_uses_four_head_only_demonstrations():
    data = observation()
    result = ColorOrderInputs(visual_context=True)(data)
    assert list(result["image"]) == list(ICL_IMAGE_KEYS)
    assert len(result["image"]) == 7
    assert ICL_IMAGE_KEYS[3:] == tuple(f"demo_{i}_base_0_rgb" for i in range(4))
    assert result["prompt"] == ""
    np.testing.assert_array_equal(result["state"], data["state"])
    for index, key in enumerate(ICL_IMAGE_KEYS[3:]):
        assert np.all(result["image"][key] == index + 1)
        assert result["image_mask"][key]
    regular = ColorOrderInputs()(data)
    assert regular["prompt"] == data["prompt"]
    assert len(regular["image"]) == 3
    del data["context_images"]["demo_3_cam_high"]
    with pytest.raises(ValueError, match="four demonstration"):
        ColorOrderInputs(visual_context=True)(data)


def test_preprocessing_and_prefix_keep_explicit_temporal_order():
    cfg = config.get_config("pi05_color_order_icl").model
    obs = cfg.fake_obs(batch_size=1)
    # Deliberately reverse dictionary order, as pytree serialization may reorder it.
    images = {key: jnp.full((1, 224, 224, 3), float(index))
              for index, key in reversed(list(enumerate(ICL_IMAGE_KEYS)))}
    obs = dataclasses.replace(obs, images=images, tokenized_prompt=None, tokenized_prompt_mask=None)
    obs = model.preprocess_observation(None, obs, image_keys=cfg.image_keys)
    assert tuple(obs.images) == ICL_IMAGE_KEYS
    # Replace only the expensive vision encoder. Exercise real prefix assembly.
    encoder = lambda image, train: (image[:, 0, 0, :1][:, None, :], None)
    instance = SimpleNamespace(image_keys=cfg.image_keys, PaliGemma=SimpleNamespace(img=encoder))
    tokens, mask, _ = pi0.Pi0.embed_prefix(instance, obs)
    np.testing.assert_array_equal(tokens[0, :, 0], np.arange(7))
    assert mask.shape == (1, 7)
    assert bool(mask.all())


def test_token_budget_and_state_only_conditioning():
    tokenizer = PaligemmaTokenizer(max_len=2048)
    root = Path(__file__).resolve().parents[4]
    templates = json.loads((root / "description/task_instruction/blocks_ranking_color_order.json").read_text())
    state = np.full(14, 0.99, dtype=np.float32)
    prompts = [s.format(A="red block", B="green block", C="blue block")
               for s in templates["seen"] + templates["unseen"]] + [""]
    for prompt in prompts:
        _, mask = tokenizer.tokenize(prompt, state)
        assert int(mask.sum()) < 256
    data = ColorOrderInputs(visual_context=True)(observation())
    tokenized = transforms.TokenizePrompt(PaligemmaTokenizer(256), discrete_state_input=True)(data)
    expected, mask = PaligemmaTokenizer(256).tokenize("", data["state"])
    np.testing.assert_array_equal(tokenized["tokenized_prompt"], expected)
    np.testing.assert_array_equal(tokenized["tokenized_prompt_mask"], mask)


def test_training_schedule_and_full_parameter_filter():
    from flax import nnx

    for name in ("pi05_color_order_language", "pi05_color_order_icl"):
        cfg = config.get_config(name)
        assert (cfg.batch_size, cfg.fsdp_devices, cfg.num_train_steps) == (256, 8, 30000)
        assert (cfg.model.action_horizon, cfg.model.max_token_len) == (50, 256)
        schedule = cfg.lr_schedule.create()
        assert float(schedule(1000)) == pytest.approx(2e-5)
        assert float(schedule(30000)) == pytest.approx(2e-6)
        assert cfg.trainable_filter(("encoder", "kernel"), nnx.Param(jnp.ones(1)))
        assert cfg.trainable_filter(("action_expert", "kernel"), nnx.Param(jnp.ones(1)))
        saved = [step + cfg.checkpoint_step_offset for step in range(cfg.num_train_steps)
                 if (step + cfg.checkpoint_step_offset) % cfg.save_interval == 0]
        assert saved == [15000, 30000]
