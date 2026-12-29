"""Three current cameras plus four ordered head-camera visual demonstrations."""
import dataclasses

import numpy as np

from openpi.policies import aloha_policy
from openpi.training.color_order_dataset import CONTEXT_CAMERAS, CONTEXT_KEYS, CONTEXT_MODEL_CAMERAS


@dataclasses.dataclass(frozen=True)
class ColorOrderInputs:
    visual_context: bool = False

    def __call__(self, data):
        inputs = aloha_policy.AlohaInputs(adapt_to_pi=False)(dict(data))
        if not self.visual_context:
            return inputs
        context = data.get("context_images", {})
        if set(context) != set(CONTEXT_KEYS):
            raise ValueError("ICL needs four demonstration frames from the head camera only.")
        for frame in range(4):
            for source, dest in zip(CONTEXT_CAMERAS, CONTEXT_MODEL_CAMERAS, strict=True):
                image = np.asarray(context[f"demo_{frame}_{source}"])
                if image.ndim != 3 or image.shape[0] != 3:
                    raise ValueError(f"Expected CHW context image, got {image.shape}")
                if np.issubdtype(image.dtype, np.floating):
                    image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
                inputs["image"][f"demo_{frame}_{dest}"] = np.transpose(image, (1, 2, 0))
                inputs["image_mask"][f"demo_{frame}_{dest}"] = np.bool_(True)
        # Retain discrete state tokenization, but no task language or order label.
        inputs["prompt"] = ""
        return inputs
