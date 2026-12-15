import numpy as np

from src.bots import GENERATORS, KEYS, PAIRS, _assemble


def fake_human(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return {"H": rng.uniform(0.05, 0.15, (n, KEYS)), "DD": rng.uniform(0.1, 0.5, (n, PAIRS))}


def test_assemble_uses_the_dataset_column_order():
    h = np.arange(KEYS, dtype=float)[None] / 100
    dd = np.arange(PAIRS, dtype=float)[None] / 10 + 1
    row = _assemble(h, dd)[0]
    assert row.shape == (3 * PAIRS + 1,)
    for k in range(PAIRS):
        H, DD, UD = row[3 * k : 3 * k + 3]
        assert H == h[0, k] and DD == dd[0, k]
        assert np.isclose(UD, DD - H)  # up-down = down-down minus hold
    assert row[-1] == h[0, PAIRS]


def test_every_generator_has_the_right_shape_and_is_seeded():
    human = fake_human()
    for name, gen in GENERATORS.items():
        a = gen(25, np.random.default_rng(1), human)
        b = gen(25, np.random.default_rng(1), human)
        assert a.shape == (25, 3 * PAIRS + 1), name
        assert np.array_equal(a, b), name
        assert np.isfinite(a).all(), name


def test_constant_bot_is_nearly_constant():
    x = GENERATORS["constant"](500, np.random.default_rng(0), fake_human())
    assert x.std(0).max() < 0.005


def test_marginal_bot_only_uses_real_values():
    human = fake_human()
    x = GENERATORS["marginal"](100, np.random.default_rng(0), human)
    holds = x[:, [3 * k for k in range(PAIRS)] + [3 * PAIRS]]
    for k in range(KEYS):
        assert np.isin(holds[:, k], human["H"][:, k]).all()


def test_replay_stays_close_to_a_recorded_attempt():
    human = {"H": np.full((1, KEYS), 0.1), "DD": np.full((1, PAIRS), 0.3)}
    x = GENERATORS["replay"](200, np.random.default_rng(0), human)
    holds = x[:, [3 * k for k in range(PAIRS)]]
    assert np.abs(holds - 0.1).max() < 0.03  # 5 ms noise, 6 sigma
