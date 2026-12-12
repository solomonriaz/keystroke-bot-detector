"""Simulated scripted typists for the password ".tie5Roanl" + Return.

The CMU data contains only people. These generators stand in for scripts
that type the same password, from naive to adversarial. Each returns hold
times (H, 11 keys) and key-down to key-down intervals (DD, 10 pairs) in
seconds; up-down times are derived as UD = DD - H of the previous key,
exactly as the timings relate in the real data.
"""

import numpy as np

KEYS = 11
PAIRS = 10


def _assemble(h: np.ndarray, dd: np.ndarray) -> np.ndarray:
    """Interleave into the dataset's column order: H, DD, UD per key pair."""
    ud = dd - h[:, :PAIRS]
    cols = []
    for k in range(PAIRS):
        cols += [h[:, k], dd[:, k], ud[:, k]]
    cols.append(h[:, PAIRS])
    return np.stack(cols, axis=1)


def constant(n, rng, human):
    """Fixed delays, as a plain `sleep(0.1)` loop would, with 1 ms of
    timer noise."""
    h = 0.08 + rng.normal(0, 0.001, (n, KEYS))
    dd = 0.20 + rng.normal(0, 0.001, (n, PAIRS))
    return _assemble(h, dd)


def uniform(n, rng, human):
    """Each delay drawn uniformly from a plausible range."""
    return _assemble(rng.uniform(0.05, 0.15, (n, KEYS)), rng.uniform(0.10, 0.40, (n, PAIRS)))


def gaussian(n, rng, human):
    """Normal jitter around the average human hold and interval."""
    h = rng.normal(0.09, 0.02, (n, KEYS)).clip(0.02)
    dd = rng.normal(0.25, 0.08, (n, PAIRS)).clip(0.03)
    return _assemble(h, dd)


def per_key(n, rng, human):
    """Normal jitter with each key's own human mean and spread: the right
    rhythm for this password, but every key independent."""
    h_cols, dd_cols = human["H"], human["DD"]
    h = rng.normal(h_cols.mean(0), h_cols.std(0), (n, KEYS)).clip(0.02)
    dd = rng.normal(dd_cols.mean(0), dd_cols.std(0), (n, PAIRS)).clip(0.03)
    return _assemble(h, dd)


def marginal(n, rng, human):
    """Every timing copied from a different real person's attempt: each
    number is genuinely human, but they do not belong together."""
    h_cols, dd_cols = human["H"], human["DD"]
    h = np.stack([rng.choice(h_cols[:, k], n) for k in range(KEYS)], 1)
    dd = np.stack([rng.choice(dd_cols[:, k], n) for k in range(PAIRS)], 1)
    return _assemble(h, dd)


def replay(n, rng, human):
    """A recorded human attempt played back with 5 ms of noise. In
    principle indistinguishable from a person; included to show where
    timing alone stops working."""
    idx = rng.integers(0, len(human["H"]), n)
    h = (human["H"][idx] + rng.normal(0, 0.005, (n, KEYS))).clip(0.01)
    dd = (human["DD"][idx] + rng.normal(0, 0.005, (n, PAIRS))).clip(0.01)
    return _assemble(h, dd)


GENERATORS = {
    "constant": constant,
    "uniform": uniform,
    "gaussian": gaussian,
    "per_key": per_key,
    "marginal": marginal,
    "replay": replay,
}
