"""Make the v5 golden fixture from the original ClawGrab cell of the PicoVLA-D page.

The script reads the code cell that defines ClawGrab from the page notebook and runs it as is.
It runs on the CPU, so the fixture matches the CPU tests of the package.

Usage:
    uv run python tests/fixtures/make_v5_golden.py <path to picovla/index.ipynb> [<output .npz>]

The fixture holds four fixed layouts. The catch and slip draws are forced: every catch
succeeds and no slip happens. The page's scripted expert acts for 60 steps with its own seeded
generator. The fixture stores the layouts, the actions, the images before every step and after
the last, the claw paths, the rewards and the done flags. It also stores `v5_expert_rate`, the
delivery rate of the expert with binned actions on ClawGrab(500, seed=123), reference start,
with the original generator.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""       # CPU only, before torch and warp load

import json
import sys
from pathlib import Path

import numpy as np
import torch

# Fixed layouts: square x positions, target color index, template index.
LAYOUTS = [
    ((0.30, 0.55, 0.80), 0, 0),
    ((0.85, 0.60, 0.35), 2, 1),
    ((0.27, 0.50, 0.90), 1, 2),
    ((0.70, 0.40, 0.90), 1, 0),
]
EXPERT_SEED = 7          # seed of the expert's aiming generator in the golden run
STEPS = 60


class ForcedDraws:
    """Stand-in for the environment generator that forces every catch and blocks every slip.

    ClawGrab.step calls random() twice per step: first for the catch draws, then for the slip
    draws. Calls alternate in that order, so odd calls are catches and even calls are slips.
    A catch happens when u < p_catch, so 0.0 always catches. A slip happens when u < p_slip,
    so a value just below 1.0 never slips.
    """

    def __init__(self):
        """Start at the catch call.

        Args:
            None.

        Returns:
            None.
        """
        self.calls = 0

    def random(self, size):
        """Forced uniform draws for one call of step().

        Args:
            size: number of draws asked for.

        Returns:
            float64 array of length size: zeros on catch calls, 1 - 1e-12 on slip calls.
        """
        kind = "catch" if self.calls % 2 == 0 else "slip"
        self.calls += 1
        return np.zeros(size) if kind == "catch" else np.full(size, 1.0 - 1e-12)


def load_page(notebook):
    """Run the ClawGrab cell of the page notebook and return its namespace.

    Args:
        notebook: path to picovla/index.ipynb.

    Returns:
        dict with the names the cell defines: ClawGrab, expert_action, to_tokens, from_tokens, START and more.
    """
    nb = json.loads(Path(notebook).read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell = next(s for s in cells if "class ClawGrab" in s)
    ns = {"np": np, "torch": torch, "__name__": "v5_page"}
    exec(compile(cell, f"{notebook}:ClawGrab", "exec"), ns)
    return ns


def golden_run(ns):
    """Run the expert on the four fixed layouts with forced draws.

    Args:
        ns: namespace of the page cell.

    Returns:
        dict of arrays: square_x (4, 3), target (4,), template (4,), actions (STEPS, 4, 3),
        images (STEPS + 1, 4, 3, IMG, IMG), claw (STEPS + 1, 4, 2), closed (STEPS + 1, 4),
        sq (STEPS + 1, 4, 3, 2), reward (STEPS, 4), done (STEPS, 4).
    """
    env = ns["ClawGrab"](len(LAYOUTS), seed=0)
    n = env.n
    env._pull()
    for i, (x, target, template) in enumerate(LAYOUTS):
        env._q[i] = 0.0
        env._q[i, :, 0], env._q[i, :, 2], env._q[i, :, 6] = x, ns["HALF"], 1.0
        env._touched[i] = True
        env.target[i], env.template[i] = target, template
    env._push(False)
    env._pull()
    env.rng = ForcedDraws()
    rng = np.random.default_rng(EXPERT_SEED)
    images, claw, closed, sq, actions, reward, done = [], [], [], [], [], [], []

    def snap():
        """Record the observation and state before a step.

        Args:
            None.

        Returns:
            None.
        """
        images.append(env.observe()[0])
        claw.append(env.claw.copy())
        closed.append(env.closed.copy())
        sq.append(env.sq.copy())

    for _ in range(STEPS):
        snap()
        a = ns["expert_action"](env, rng)
        r, d = env.step(a)
        actions.append(a)
        reward.append(r)
        done.append(d)
    snap()
    return dict(
        square_x=np.array([l[0] for l in LAYOUTS], np.float64),
        target=np.array([l[1] for l in LAYOUTS]),
        template=np.array([l[2] for l in LAYOUTS]),
        actions=np.array(actions, np.float32),
        images=np.array(images, np.float32),
        claw=np.array(claw, np.float32),
        closed=np.array(closed),
        sq=np.array(sq, np.float32),
        reward=np.array(reward, np.float32),
        done=np.array(done),
    )


def expert_rate(ns, n=500, seed=123):
    """Delivery rate of the page's expert with binned actions, as expert_with_bins on the page.

    Args:
        ns: namespace of the page cell.
        n: number of environments.
        seed: seed of the environments; the expert's generator uses seed + 1.

    Returns:
        float, the share of environments in which the named square was delivered.
    """
    env = ns["ClawGrab"](n, seed=seed)
    rng = np.random.default_rng(seed + 1)
    alive, succ = np.ones(n, bool), np.zeros(n, bool)
    while alive.any():
        a = ns["from_tokens"](ns["to_tokens"](ns["expert_action"](env, rng)))
        r, d = env.step(a)
        succ |= (r > 0) & alive
        alive &= ~d
    return float(succ.mean())


def main(argv):
    """Write the fixture.

    Args:
        argv: command line, argv[1] the notebook path, argv[2] the optional output path.

    Returns:
        None.
    """
    notebook = argv[1]
    out = Path(argv[2]) if len(argv) > 2 else Path(__file__).with_name("v5_golden.npz")
    ns = load_page(notebook)
    data = golden_run(ns)
    data["v5_expert_rate"] = np.float64(expert_rate(ns))
    data["expert_seed"] = np.int64(EXPERT_SEED)
    data["device"] = np.array("cpu")
    np.savez_compressed(out, **data)
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB); done at step",
          [int(np.argmax(data["done"][:, i])) for i in range(len(LAYOUTS))],
          "reward", data["reward"].sum(0).tolist(), "v5_expert_rate", data["v5_expert_rate"])


if __name__ == "__main__":
    main(sys.argv)
