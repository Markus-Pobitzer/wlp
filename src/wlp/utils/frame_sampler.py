"""Utility functions for sampling frames."""

import random


def sample_evenly_spaced_indices(num_frames, max_num_frames):
    """
    Returns evenly spaced indices to sample `max_num_frames` from `num_frames`.

    Args:
        num_frames (int): Total number of frames available.
        max_num_frames (int): Number of frames to sample.

    Returns:
        List[int]: List of selected indices.
    """
    if num_frames <= max_num_frames:
        return list(range(num_frames))
    step = num_frames / max_num_frames
    return [int(i * step) for i in range(max_num_frames)]


def sample_block_indices(num_frames, max_num_frames):
    """
    Returns a contiguous block of indices to sample `max_num_frames` from `num_frames`.

    Args:
        num_frames (int): Total number of frames available.
        max_num_frames (int): Number of frames to sample.

    Returns:
        List[int]: List of selected indices.
    """
    if num_frames <= max_num_frames:
        return list(range(num_frames))
    start = random.randint(0, num_frames - max_num_frames)
    return list(range(start, start + max_num_frames))
