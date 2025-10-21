"""Utility functions for sampling frames."""

import random
from typing import List


def sample_randomly_by_bins(
    num_frames: int,
    max_num_frames: int,
) -> List[int]:
    """
    Split [0, num_frames-1] into `max_num_frames` bins.
    - First bin -> always take 0
    - Last bin -> always take num_frames-1
    - Middle bins -> pick one random index from each bin

    If max_num_frames is <= 1, returns [num_frames - 1].

    Args:
        num_frames: total number of frames (>= 0).
        max_num_frames: maximum number of frames to sample (>= 0).

    Returns:
        A sorted list of indices (unique, length <= max_num_frames).
    """
    if num_frames <= max_num_frames:
        return list(range(num_frames))

    if max_num_frames <= 1:
        return [num_frames - 1]

    indices: List[int] = []
    for i in range(max_num_frames):
        start = (i * num_frames) // max_num_frames
        end = ((i + 1) * num_frames) // max_num_frames - 1
        if start > end:
            continue

        if i == 0:
            idx = 0
        elif i == max_num_frames - 1:
            idx = num_frames - 1
        else:
            idx = random.randint(start, end)

        if not indices or indices[-1] != idx:
            indices.append(idx)

    return indices


def sample_evenly_spaced_indices(num_frames: int, max_num_frames: int) -> List[int]:
    """
    Sample up to `max_num_frames` evenly spaced indices from [0, num_frames - 1].

    If max_num_frames is <= 1, returns [num_frames - 1].

    Args:
        num_frames (int): Total number of frames available.
        max_num_frames (int): Number of frames to sample.

    Returns:
        List[int]: List of selected indices.
    """
    if num_frames <= max_num_frames:
        return list(range(num_frames))

    if max_num_frames <= 1:
        return [num_frames - 1]

    last = num_frames - 1
    slots = max_num_frames - 1
    return [(i * last) // slots for i in range(max_num_frames)]


def sample_block_indices(num_frames: int, max_num_frames: int) -> List[int]:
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
