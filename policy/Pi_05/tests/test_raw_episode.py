"""Compatibility with actual RoboTwin HDF5 state and instruction layouts."""
import json

import h5py
import numpy as np
import pytest

from openpi.training.raw_episode import decode_instructions, read_joint_state


@pytest.mark.parametrize("column_gripper", [False, True])
def test_joint_state_accepts_vector_and_column_grippers(tmp_path, column_gripper):
    path = tmp_path / "episode.hdf5"
    with h5py.File(path, "w") as episode:
        for side, offset in (("left", 0), ("right", 100)):
            episode[f"state/{side}_arm_joint_states"] = np.arange(18).reshape(3, 6) + offset
            gripper = np.arange(3) + offset + 20
            episode[f"state/{side}_ee_joint_states"] = gripper[:, None] if column_gripper else gripper
        state = read_joint_state(episode)
    assert state.shape == (3, 14)
    assert state.dtype == np.float32
    np.testing.assert_array_equal(state[:, 6], [20, 21, 22])
    np.testing.assert_array_equal(state[:, 13], [120, 121, 122])


def test_joint_state_rejects_misaligned_frames(tmp_path):
    with h5py.File(tmp_path / "episode.hdf5", "w") as episode:
        episode["state/left_arm_joint_states"] = np.zeros((3, 6))
        episode["state/left_ee_joint_states"] = np.zeros((2, 1))
        with pytest.raises(ValueError, match="frame"):
            read_joint_state(episode)


@pytest.mark.parametrize("value", [
    json.dumps(["First instruction.", "Second instruction."]),
    np.array(["First instruction.", "Second instruction."]),
])
def test_decode_json_scalar_and_string_array_in_original_order(value):
    assert decode_instructions(value) == ["First instruction.", "Second instruction."]


def test_decode_single_plain_instruction():
    assert decode_instructions("Arrange red, blue, green.") == ["Arrange red, blue, green."]


@pytest.mark.parametrize("value", ['[]', '["valid", ""]', '["valid", 1]', '["broken"', 'null'])
def test_rejects_invalid_instruction_data(value):
    with pytest.raises(ValueError, match="instruction"):
        decode_instructions(value)
