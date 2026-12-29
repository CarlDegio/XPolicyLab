"""Read the state and language layouts used by collected RoboTwin episodes."""
import json

import numpy as np


def decode_instructions(value) -> list[str]:
    """Accept a JSON scalar, a plain string, or an HDF5 string array."""
    array = np.asarray(value)
    if array.ndim == 0:
        text = array.item()
        if not isinstance(text, str):
            raise ValueError("Episode instructions must contain text.")
        if text.lstrip().startswith(("[", "{", '"')) or text.strip() in ("null", "true", "false"):
            try:
                instructions = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError("Invalid JSON episode instructions.") from error
            if isinstance(instructions, str):
                instructions = [instructions]
        else:
            instructions = [text]
    elif array.ndim == 1:
        instructions = array.tolist()
    else:
        raise ValueError("Episode instructions must be a scalar or one-dimensional array.")
    if not isinstance(instructions, list) or not instructions or any(
        not isinstance(text, str) or not text.strip() for text in instructions
    ):
        raise ValueError("Episode instructions must be a nonempty list of nonempty strings.")
    return instructions


def read_joint_state(episode) -> np.ndarray:
    """Preserve left/right joint order and accept grippers shaped (T,) or (T, 1)."""
    sides = []
    for side in ("left", "right"):
        arm = np.asarray(episode[f"state/{side}_arm_joint_states"], dtype=np.float32)
        gripper = np.asarray(episode[f"state/{side}_ee_joint_states"], dtype=np.float32)
        if arm.ndim != 2 or gripper.ndim not in (1, 2):
            raise ValueError(f"Invalid {side} arm/gripper dimensions: {arm.shape}, {gripper.shape}.")
        if gripper.ndim == 1:
            gripper = gripper[:, None]
        if len(arm) != len(gripper):
            raise ValueError(f"Mismatched {side} arm/gripper frame counts.")
        sides.append(np.concatenate([arm, gripper], axis=1))
    if len(sides[0]) != len(sides[1]):
        raise ValueError("Mismatched left/right state frame counts.")
    state = np.concatenate(sides, axis=1)
    if not np.isfinite(state).all():
        raise ValueError("Episode joint state contains nonfinite values.")
    return state
