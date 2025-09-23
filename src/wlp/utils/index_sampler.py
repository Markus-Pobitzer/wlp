import random
from typing import List, Optional


CASES = (
    "first_only",
    "last_only",
    "first_and_last",
    "center",
    "prefix",
    "random_small",
)


def select_indices(
    num_frames: int,
    mode: Optional[str] = None,
    rng: Optional[random.Random] = None,
    max_random_frac: float = 0.1,
) -> List[int]:
    """
    Selects frame indices from [0, num_frames-1] following one of these patterns:
      - 'first_only'       -> [0]
      - 'last_only'        -> [num_frames-1]
      - 'first_and_last'   -> [0, num_frames-1]  (deduped if num_frames == 1)
      - 'center'           -> [i] where i is near the middle frame
      - 'prefix'           -> [0, 1, ..., N-1] with 1 <= N < num_frames/2 (best-effort for tiny num_frames)
      - 'random_small'     -> k random distinct indices, with 1 <= k <= floor(max_random_frac * num_frames) (>=1)

    If `mode` is None, a mode is chosen uniformly at random.

    Params:
        num_frames : int
            Total number of frames. Must be >= 1.
        mode : Optional[str]
            One of the names above, or None for random choice.
        rng : Optional[random.Random]
            Random generator for reproducibility. Defaults to module-level `random`.
        max_random_frac : float
            Upper bound fraction for 'random_small'. Will be clipped to (0, 1].

    Returns:
        List[int]:
            An empty list if num frames < 1 or mode is unknown.
            Otherwise a non-empty list of unique indices in ascending order.
    """
    if num_frames < 1:
        return []

    r = rng or random

    if mode is None:
        mode = r.choice(CASES)
    elif mode not in CASES:
        return []

    # Clamp max_random_frac to (0, 1]
    max_random_frac = max(1e-9, min(1.0, float(max_random_frac)))

    # Helpers
    def center_index() -> int:
        # Choose an index around the center within a small window (±5% of length), clipped to valid range.
        mid = (num_frames - 1) // 2
        window = max(0, int(0.05 * num_frames))
        low = max(0, mid - window)
        high = min(num_frames - 1, mid + window)
        return r.randint(low, high)

    if mode == "first_only":
        indices = [0]

    elif mode == "last_only":
        indices = [num_frames - 1]

    elif mode == "first_and_last":
        indices = sorted({0, num_frames - 1})

    elif mode == "center":
        indices = [center_index()]

    elif mode == "prefix":
        if num_frames == 1:
            indices = [0]
        else:
            # Need N < num_frames/2; best effort for tiny num_frames.
            # For num_frames >= 3, N_max >= 1; for num_frames == 2, this constraint is impossible,
            # so we default to [0].
            if num_frames >= 3:
                n_max = max(1, num_frames // 2 - 1)  # ensures n_max >= 1
                N = r.randint(1, n_max)
                indices = list(range(N))
            else:
                indices = [0]

    elif mode == "random_small":
        # Choose k in [1, floor(max_random_frac * num_frames)] (ensure at least 1)
        k_max = max(1, int(num_frames * max_random_frac))
        k = r.randint(1, k_max)
        indices = sorted(r.sample(range(num_frames), k))

    else:
        # Should never happen due to earlier checks
        return []

    return indices
