# keystroke-bot-detector

[![tests](https://github.com/solomonriaz/keystroke-bot-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/keystroke-bot-detector/actions/workflows/tests.yml)

Can you tell a person from a script just by how they type a password?
This trains a detector on 20,400 real attempts at typing `.tie5Roanl`
(51 people, 400 each) and tests it against six simulated typing scripts,
from a fixed `sleep()` loop to a replay of a recorded human.

The short answer: naive scripts are easy, scripts that copy human timing
statistics are hard, and a replayed human attempt is out of reach for
timing alone. The numbers below show where each line falls.

> **The bots are simulated.** The CMU dataset contains only people. The
> scripts are written in `src/bots.py` and described there; nothing here
> was measured against real bot traffic.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="The closer a script copies a person, the less often it is caught. fixed delays 100.00%; random delays 92.30%; jitter around an average person 90.38%; each key's own human timing 73.95%; timings mixed from real attempts 23.47%; replay of a real attempt 0.55%">
</picture>

## Results

From `metrics.json`, written by `python train.py`. People are split by
person: the 15 test typists are never seen in training, and the alert
threshold is set to challenge 1% of a separate group of 8 validation
typists. "Caught" is the share of 4,000 simulated attempts flagged;
"challenged" is the share of real test attempts flagged.

**When the script's kind was in training** (new people, fresh samples):

| Script | What it does | Caught | People challenged | ROC-AUC |
|---|---|---:|---:|---:|
| constant | fixed delays, 1 ms timer noise | 100% | 0.3% | 1.000 |
| uniform | each delay uniform in a plausible range | 92.3% | 0.4% | 0.998 |
| gaussian | normal jitter around the average person | 90.4% | 0.4% | 0.997 |
| per_key | each key's own human mean and spread | 74.0% | 0.3% | 0.986 |
| marginal | every timing copied from a different real attempt | 23.5% | 0.3% | 0.919 |
| replay | a real attempt played back with 5 ms noise | 0.5% | 0.4% | 0.537 |

**When the script's kind was left out of training**, the realistic case
for a script nobody has seen before:

| Script | Model alone: caught | Model or rule: caught | People challenged (model or rule) |
|---|---:|---:|---:|
| constant | **0.0%** | **100%** | 0.2% |
| uniform | 79.9% | 78.7% | 0.4% |
| gaussian | 64.9% | 71.2% | 0.3% |
| per_key | 47.3% | 36.8% | 0.2% |
| marginal | 6.1% | 3.7% | 0.3% |
| replay | 0.4% | 0.4% | 0.3% |

**Baseline**, a single hand rule ("too steady to be human": low variation
in the key-to-key rhythm): it catches 100% of constant, 13.9% of uniform,
33.6% of gaussian, and almost none of the rest.

## What the numbers say

- **A model can miss the easiest bot.** Trained without fixed-delay
  scripts, the gradient-boosted model catches none of them, though they
  are far from every human. Trees cannot extrapolate: a value beyond
  everything seen in training falls in the same leaf as the nearest
  training data, which here is people. Its ROC-AUC is still 0.985, so the
  ranking is fine and the threshold is what fails. The one-line rule
  catches all of them, and model-or-rule keeps both.
- **Combining is not free.** Splitting the 1% budget between model and
  rule helps on constant and gaussian but costs recall on per_key and
  marginal. With a fixed budget for challenging people, every extra
  detector takes threshold room from the others.
- **Copying human statistics works.** A script that samples each timing
  from real data (marginal) is caught 6% of the time when unseen. What
  gives it away at all is that the numbers come from different people.
- **Replay is out of reach.** A recorded attempt is real human timing.
  No detector that sees only one attempt's timings can catch it. That
  takes other signals: repeated identical attempts, the device, the
  network.

## Features

Each attempt has 31 timings: how long each of 11 keys is held (H), the
time from one key down to the next key down (DD), and from one key up to
the next key down (UD, negative when keys overlap). On top of those,
`train.py` adds nine per-attempt statistics, including the variation of
holds and intervals, the share of overlapping keys, total time, and how
jumpy the rhythm is. The model is scikit-learn's
`HistGradientBoostingClassifier`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install pytest && pytest -q   # unit tests, no data needed
python scripts/download.py   # fetches the CMU data into data/
python train.py              # prints the tables and writes metrics.json
```

It takes about 15 seconds on a laptop. The seed is fixed, so the numbers
reproduce.

## Limitations

- **Simulated bots.** Real scripts may behave differently from these six,
  better or worse.
- **One password, one keyboard.** Every attempt is the same 10 characters
  on the same lab setup. Timings on phones, other layouts or free text
  will differ.
- **Practised typists.** Each person typed the password 400 times over
  eight sessions, so many attempts are far more fluent than a first try.
- **Timing only.** No mouse, device or network signals, which is where
  replay would have to be caught.

## Data

[CMU Keystroke Dynamics Benchmark Data Set](https://www.cs.cmu.edu/~keystroke/).
Kevin S. Killourhy and Roy A. Maxion, "Comparing Anomaly-Detection
Algorithms for Keystroke Dynamics", *DSN 2009*. The data is downloaded
from the authors' page by `scripts/download.py` and is not included in
this repository.

## License

MIT, for the code in this repository.
