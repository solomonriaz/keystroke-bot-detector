"""Tell people from scripts by how they type one password.

    python scripts/download.py && python train.py

Every number in the README comes from the metrics.json this writes.
"""

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.bots import GENERATORS

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 11
BOTS_PER_GENERATOR = 4000
HUMAN_FPR = 0.01  # the share of real people we accept being challenged


def summary(x: np.ndarray) -> np.ndarray:
    """Per-attempt statistics a script tends to get wrong."""
    h, dd, ud = x[:, 0::3], x[:, 1::3], x[:, 2::3]
    def cv(a):
        return a.std(1) / (a.mean(1) + 1e-9)
    return np.stack(
        [
            h.mean(1), h.std(1), cv(h),
            dd.mean(1), dd.std(1), cv(dd),
            (ud < 0).mean(1),  # overlapping keys: next key down before release
            dd.sum(1),  # total time to type the password
            np.abs(np.diff(dd, axis=1)).mean(1),  # how jumpy the rhythm is
        ],
        axis=1,
    )


def features(x: np.ndarray) -> np.ndarray:
    return np.hstack([x, summary(x)])


def stats(frame: pd.DataFrame) -> dict:
    return {
        "H": frame.filter(like="H.").to_numpy(),
        "DD": frame.filter(like="DD.").to_numpy(),
    }


def bots(names, n, rng, human) -> tuple[np.ndarray, list[str]]:
    xs, tags = [], []
    for name in names:
        xs.append(GENERATORS[name](n, rng, human))
        tags += [name] * n
    return np.vstack(xs), tags


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "DSL-StrongPasswordData.csv")
    timing = [c for c in df.columns if c[:2] in ("H.", "DD", "UD")]
    rng = np.random.default_rng(SEED)

    # Split people, not attempts: test typists are never seen in training.
    subjects = np.array(sorted(df["subject"].unique()))
    rng.shuffle(subjects)
    test_s, val_s, train_s = subjects[:15], subjects[15:23], subjects[23:]
    part = {name: df[df["subject"].isin(s)] for name, s in
            [("train", train_s), ("val", val_s), ("test", test_s)]}
    humans = {k: v[timing].to_numpy() for k, v in part.items()}

    metrics: dict = {
        "data": {
            "people": int(len(subjects)),
            "attempts_per_person": int(df.groupby("subject").size().iloc[0]),
            "people_train_val_test": [len(train_s), len(val_s), len(test_s)],
            "simulated_attempts_per_generator": BOTS_PER_GENERATOR,
            "human_fpr_target": HUMAN_FPR,
        }
    }

    def steadiness(x):
        """Hand rule: "too steady to be human" (low variation in rhythm)."""
        return -summary(x)[:, 5]

    def run(train_gens: list[str], test_gen: str) -> dict:
        xb, _ = bots(train_gens, BOTS_PER_GENERATOR, rng, stats(part["train"]))
        x = np.vstack([humans["train"], xb])
        y = np.r_[np.zeros(len(humans["train"])), np.ones(len(xb))]
        model = HistGradientBoostingClassifier(max_iter=300, random_state=SEED)
        model.fit(features(x), y)
        # Threshold: the score that challenges 1% of validation people.
        cut = np.quantile(model.predict_proba(features(humans["val"]))[:, 1], 1 - HUMAN_FPR)
        xt, _ = bots([test_gen], BOTS_PER_GENERATOR, rng, stats(part["test"]))
        human_score = model.predict_proba(features(humans["test"]))[:, 1]
        bot_score = model.predict_proba(features(xt))[:, 1]
        # Model or rule, each given half the 1% budget on validation people.
        half = 1 - HUMAN_FPR / 2
        m_cut = np.quantile(model.predict_proba(features(humans["val"]))[:, 1], half)
        r_cut = np.quantile(steadiness(humans["val"]), half)
        both_h = (human_score > m_cut) | (steadiness(humans["test"]) > r_cut)
        both_b = (bot_score > m_cut) | (steadiness(xt) > r_cut)
        return {
            "bots_caught": round(float((bot_score > cut).mean()), 4),
            "people_challenged": round(float((human_score > cut).mean()), 4),
            "roc_auc": round(float(roc_auc_score(
                np.r_[np.zeros(len(human_score)), np.ones(len(bot_score))],
                np.r_[human_score, bot_score])), 4),
            "with_rule_bots_caught": round(float(both_b.mean()), 4),
            "with_rule_people_challenged": round(float(both_h.mean()), 4),
        }

    names = list(GENERATORS)
    # Seen: the test script's kind was in training (new people, new samples).
    metrics["seen_generator"] = {g: run(names, g) for g in names}
    # Unseen: the test script's kind was left out of training entirely.
    metrics["unseen_generator"] = {g: run([n for n in names if n != g], g) for g in names}

    # Baseline: the steadiness rule alone.
    cut = np.quantile(steadiness(humans["val"]), 1 - HUMAN_FPR)
    base = {}
    for g in names:
        xt, _ = bots([g], BOTS_PER_GENERATOR, rng, stats(part["test"]))
        hs, bs = steadiness(humans["test"]), steadiness(xt)
        base[g] = {
            "bots_caught": round(float((bs > cut).mean()), 4),
            "people_challenged": round(float((hs > cut).mean()), 4),
            "roc_auc": round(float(roc_auc_score(
                np.r_[np.zeros(len(hs)), np.ones(len(bs))], np.r_[hs, bs])), 4),
        }
    metrics["baseline_steadiness_rule"] = base

    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    for section in ("baseline_steadiness_rule", "seen_generator", "unseen_generator"):
        print(section)
        for g, m in metrics[section].items():
            extra = ""
            if "with_rule_bots_caught" in m:
                extra = (f"  | +rule caught {m['with_rule_bots_caught']:.3f} "
                         f"challenged {m['with_rule_people_challenged']:.3f}")
            print(f"  {g:9s} caught {m['bots_caught']:.3f}  people challenged "
                  f"{m['people_challenged']:.3f}  auc {m['roc_auc']:.3f}{extra}")


if __name__ == "__main__":
    main()
