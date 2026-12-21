"""Text of the Hugging Face dataset card of aegean-ai/clawgrab."""

from clawgrab import ENV_ID, __version__
from clawgrab.constants import IMG, N_BINS, T_MAX
from clawgrab.evalsets import SIZES

TAGS = ("rl-environment", "lerobot", "robotics", "imitation-learning")
DATASHEET_HEADINGS = ("Motivation", "Composition", "Collection process", "Uses", "Distribution", "Maintenance")
HUB_URL = "https://huggingface.co/datasets/aegean-ai/clawgrab"
IMAGE_URL = "https://huggingface.co/datasets/aegean-ai/clawgrab-operator-demos/resolve/v5/assets/clawgrab.png"
POLICY_NAMES = {"random": "Random tokens", "expert_bins": "Expert, token bins", "expert_exact": "Expert, exact moves"}
START_NAMES = {"reference_start": "Reference start", "random_start": "Random start"}


def _n(k):
    """Format an integer with thousands separators.

    Args:
        k: an integer.

    Returns:
        the number as text, for example 2,000.
    """
    return f"{int(k):,}"


SUBSET_NAMES = ("expert", "expert-all", "noisy-expert")
SIZE_BOUNDS = ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"), (1_000_000, "100K<n<1M"),
               (10_000_000, "1M<n<10M"))


def size_category(frames):
    """Hugging Face size category of a dataset with this many rows.

    Args:
        frames: number of frames (rows) over all subsets.

    Returns:
        the category text, for example "100K<n<1M".
    """
    for bound, name in SIZE_BOUNDS:
        if frames < bound:
            return name
    return "n>10M"


def _configs():
    """YAML lines of the configs block: one config per subset and one for the evaluation layouts.

    Args:
        None.

    Returns:
        the block as text. Each subset config reads <subset>/data/*/*.parquet as its train split
        (the LeRobot v3 layout data/chunk-XXX/file-XXX.parquet), "expert" is the default, and
        "eval" has the splits validation and test.
    """
    lines = ["configs:"]
    for sub in SUBSET_NAMES:
        lines += [f"- config_name: {sub}", "  data_files:", "  - split: train", f"    path: {sub}/data/*/*.parquet"]
        if sub == "expert":
            lines.append("  default: true")
    lines += ["- config_name: eval", "  data_files:", "  - split: validation", "    path: eval/validation.parquet",
              "  - split: test", "    path: eval/test.parquet"]
    return "\n".join(lines)


def _scores_table(scores):
    """Markdown table of the reference scores.

    Args:
        scores: dict from clawgrab.scores.reference_scores.

    Returns:
        Markdown text: one row per start and policy with the delivered rate, its 95% bootstrap
        interval, the mean return and the number of episodes.
    """
    rows = ["| Start | Policy | Delivered rate | 95% interval | Mean return | Episodes |", "|---|---|---|---|---|---|"]
    for start, start_name in START_NAMES.items():
        for policy, name in POLICY_NAMES.items():
            c = scores[start][policy]
            lo, hi = c["rate_ci95"]
            rows.append(f"| {start_name} | {name} | {c['delivered_rate']:.3f} | {lo:.3f} to {hi:.3f} | "
                        f"{c['mean_return']:.3f} | {_n(c['n'])} |")
    return "\n".join(rows)


def dataset_card(scores: dict, counts: dict) -> str:
    """Build the dataset card (README.md) of the Hub repository.

    Every number comes from the arguments or from the package constants. Nothing is rounded up
    or estimated here.

    Args:
        scores: dict from clawgrab.scores.reference_scores (the contents of reference_scores.json).
        counts: dict of subset name ("expert", "expert-all", "noisy-expert") to a dict with the keys
            episodes and frames, the counts the recorder reports. "expert-all" episodes is the number
            of attempts of the expert, and "noisy-expert" also needs per_rate, the episodes at each noise rate,
            rates, the list of noise rates, and delivered_per_rate, a dict of the rate as text (for example
            "0.02") to the number of delivered episodes at that rate.

    Returns:
        the card as Markdown text, with its YAML front matter.
    """
    tags = "\n".join(f"- {t}" for t in TAGS)
    sub = counts
    noisy = sub["noisy-expert"]
    rates = " and ".join(f"{r:g}" for r in noisy["rates"])
    delivered = ", and ".join(f"{_n(noisy['delivered_per_rate'][str(r)])} at rate {r:g}" for r in noisy["rates"])
    delivered = delivered.replace(" at rate", " delivered at rate", 1)
    n_val, n_test = SIZES["validation"], SIZES["test"]
    return f"""---
license: cc-by-4.0
pretty_name: ClawGrab
language:
- en
task_categories:
- robotics
size_categories:
- {size_category(sum(sub[k]["frames"] for k in SUBSET_NAMES))}
tags:
{tags}
{_configs()}
---

# ClawGrab

ClawGrab is a small simulated claw machine for imitation and reinforcement learning. Three colored squares lie on the floor of a machine. An instruction names one of them, and the episode succeeds when that square drops into the chute. This repository holds the environment version {ENV_ID}, as LeRobot v3 datasets of a scripted expert, and the fixed layouts that every result is reported on.

<img src="{IMAGE_URL}" alt="Four camera frames of one episode with the instruction grab the red square. At the start the claw hangs above the chute in the left corner, and three squares lie on the floor. The claw then closes over the red square, lifts it, and opens above the chute." width="560">

*Four camera frames of one episode, enlarged from {IMG} x {IMG} pixels. The dark box on the left is the chute.*

## Motivation

The dataset exists so that small vision-language-action policies can be trained and compared on one task that runs in minutes. It was recorded by Aegean AI for the PicoVLA pages of the course book. It replaces the earlier [ClawGrab operator demonstrations](https://huggingface.co/datasets/aegean-ai/clawgrab-operator-demos), which hold one expert's successful episodes and no evaluation layouts.

## Composition

There are three subsets, each a LeRobot v3 dataset in its own folder of this repository.

| Subset | Episodes | Frames | Content |
|---|---|---|---|
| `expert` | {_n(sub["expert"]["episodes"])} | {_n(sub["expert"]["frames"])} | The delivered episodes of {_n(sub["expert-all"]["episodes"])} attempts by the scripted expert. This is the default |
| `expert-all` | {_n(sub["expert-all"]["episodes"])} | {_n(sub["expert-all"]["frames"])} | The same {_n(sub["expert-all"]["episodes"])} attempts with the failures |
| `noisy-expert` | {_n(sub["noisy-expert"]["episodes"])} | {_n(sub["noisy-expert"]["frames"])} | {_n(sub["noisy-expert"]["per_rate"])} episodes at each of the per-step noise rates {rates}, where the noise replaces the expert's tokens with random ones. Of these, {delivered} |

Each frame holds the camera image before the action ({IMG} x {IMG} pixels, stored as PNG bytes), a 10-number state vector, the instruction as text and as word ids, the action as exact moves and as tokens, the reward, and the flags `terminated` and `truncated`. A move token is one of {N_BINS} bins per axis, and the grip token is 0 for open or 1 for closed.

An episode ends with one of three reasons: `delivered`, `wrong_square` or `time_limit`. The first two set `terminated`, and the third sets `truncated`. The step limit is {T_MAX}. A square dropped outside the chute does not end an episode.

The file `meta/clawgrab_episodes.parquet` of each subset has one row per episode with the layout id, the start rule, the seeds, the end reason, the counts of misses, slips and drops, and the final claw and square positions. LeRobot owns `meta/episodes`, so these fields live in our own file. The file `meta/clawgrab_info.json` records the environment id, the package version, the code commit and the versions of the packages that shape the data.

The evaluation layouts are in `eval/validation.parquet` ({n_val} layouts) and `eval/test.parquet` ({n_test} layouts). Each layout comes with a reference start and a random start of the claw, so one test set gives two tests.

## Collection process

A scripted expert, a short program that reads the position of the named square from the simulator, acted in the [Newton](https://github.com/newton-physics/newton) physics engine on the CPU. The expert aims a little to the right of the square's center, with a random offset drawn for every aim, so some attempts miss or fail. Every random draw of an episode is keyed by the episode seed and the step, so an episode is the same whatever batch it ran in, and recording again with the same code gives the same data columns (actions, states, end reasons, layout ids).

## Uses

Train a policy on `expert` or `expert-all` and evaluate it on the test layouts. Use `noisy-expert` to study learning from imperfect demonstrations. The data is not meant for real robots: it comes from one simulated machine drawn as {IMG} x {IMG} pixel images with flat colors, and only the squares, the named color, the wording and (in the random start) the claw start change.

## Distribution

The data is at [aegean-ai/clawgrab]({HUB_URL}) under the license CC BY 4.0. Each release is a Git tag. Load a subset with the `clawgrab` package, which warns when the dataset and the installed environment disagree:

```python
from clawgrab.data import load

dataset, episodes = load("expert", revision="v6")
```

## Maintenance

Aegean AI maintains the dataset. A change of the environment, the layouts or the file format gets a new tag and a row in the table of versions below, and an old tag never changes. Report problems on the repository's discussion page.

## Reporting protocol

Results on ClawGrab are comparable only when they follow this protocol.

- Evaluate on the {n_test} test layouts with one episode per layout, once from the reference start and once from the random start.
- Train with at least five seeds. Report the value of every seed, and the interquartile mean over seeds with a 95% stratified bootstrap interval.
- Evaluate the last checkpoint. Do not pick the best checkpoint by test score. Use the {n_val} validation layouts to choose anything.
- Run the evaluation with lerobot-eval through the clawgrab Gymnasium environment. The environment runs its physics on the CPU, so a policy can use a GPU while the episodes stay exactly repeatable.
- Report the delivered rate, the fraction of episodes that end with the named square in the chute, and the normalized score below.

The normalized score is (score - random) / (expert - random), with the scores of the same start. It is 0 for the random policy and 1 for the scripted expert with token bins.

## Reference scores

Scores of the {n_test} test layouts. The random policy draws uniform tokens at every step. The expert rows are the scripted expert, once with its moves rounded to the token bins and once with exact moves. The mean return equals the delivered rate, because the only reward is 1 for a delivery. The interval is a 95% bootstrap interval of the rate. The values are also stored in `reference_scores.json` of the package.

{_scores_table(scores)}

## Versions

| Version | Change |
|---|---|
| `v6` | First release of this repository, with the environment {ENV_ID} (package version {__version__}), three subsets in LeRobot v3 format and the fixed evaluation layouts |

## Citation

```bibtex
@misc{{aegeanai2026clawgrab,
  title        = {{{{ClawGrab}}}},
  author       = {{{{Aegean AI}}}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\\url{{{HUB_URL}}}}}
}}
```

## License

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
"""
