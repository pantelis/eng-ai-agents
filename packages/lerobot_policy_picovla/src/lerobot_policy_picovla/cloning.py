"""Behavioral cloning of PicoVLA-D and PicoVLA-C on the ClawGrab v6 demonstrations.

The settings are those of the book pages: AdamW with a one-cycle schedule that rises for a tenth of the
steps, and batches of 512 steps drawn with replacement. This module needs the clawgrab package.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from clawgrab import data
from lerobot.utils.constants import ACTION, OBS_IMAGE

from .common import PicoVLAPolicy


@dataclass
class Steps:
    """The recorded steps of a dataset, in memory on one device.

    Args:
        image: (N, 3, H, W) uint8 images.
        action: (N, 3) claw actions at the centers of the token bins.
        last: (N,) index of the last step of every step's episode.
        task: the N instructions.
    """

    image: torch.Tensor
    action: torch.Tensor
    last: torch.Tensor
    task: list[str]

    def batch(self, rows: torch.Tensor, horizon: int | None) -> dict[str, Any]:
        """A training batch in LeRobot's format.

        Args:
            rows: (B,) indices of the steps.
            horizon: actions per chunk, or None for the action of the step alone. Past the end of an episode a
                chunk repeats the last action and action_is_pad is True, as in LeRobot's own loader.

        Returns:
            observation.image in [0, 1], task and action, and for chunks action_is_pad.
        """
        out = {OBS_IMAGE: self.image[rows].float() / 255, "task": [self.task[i] for i in rows.tolist()]}
        if horizon is None:
            return {**out, ACTION: self.action[rows]}
        want, last = rows[:, None] + torch.arange(horizon, device=rows.device), self.last[rows][:, None]
        return {**out, ACTION: self.action[torch.minimum(want, last)], "action_is_pad": want > last}


def read_steps(dataset: Any, device: str | torch.device) -> Steps:
    """Read every step of a LeRobot dataset of ClawGrab into memory.

    Args:
        dataset: a LeRobotDataset, such as the first value of clawgrab.data.load.
        device: where the images and actions go.

    Returns:
        the steps, in the order of the dataset.
    """
    table = dataset.hf_dataset.with_format(None)
    images = np.stack([np.asarray(x) for x in table[OBS_IMAGE]]).transpose(0, 3, 1, 2)
    episode = np.asarray(table["episode_index"])
    if (np.diff(episode) < 0).any() or (np.diff(np.asarray(table["frame_index"]))[np.diff(episode) == 0] != 1).any():
        raise ValueError("the steps of the dataset are not in order")
    last = np.searchsorted(episode, episode, side="right") - 1
    return Steps(
        image=torch.as_tensor(images, device=device),
        action=torch.as_tensor(np.asarray(table[ACTION], np.float32), device=device),
        last=torch.as_tensor(last, device=device),
        task=list(table["instruction"]),
    )


def clone(
    policy: PicoVLAPolicy, steps: Steps, updates: int = 8000, batch: int = 512, seed: int = 0
) -> dict[str, float | int]:
    """Train a policy in place to repeat the recorded actions.

    Args:
        policy: the policy. Its configuration holds the learning rate and the weight decay.
        steps: the demonstrations.
        updates: gradient steps.
        batch: samples per gradient step.
        seed: seed of the batches. Seed torch before you build the policy to fix its first weights and the noise
            of the flow-matching loss.

    Returns:
        the smoothed loss at the end, the training time in seconds and the number of recorded steps.
    """
    config = policy.config
    horizon = config.chunk_size if config.action_delta_indices is not None else None
    opt = torch.optim.AdamW(policy.parameters(), lr=config.optimizer_lr, weight_decay=config.optimizer_weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, config.optimizer_lr, total_steps=updates, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    running, start = None, time.time()
    policy.train()
    for k in range(updates):
        rows = torch.randint(len(steps.task), (batch,), generator=g).to(steps.image.device)
        loss, _ = policy(steps.batch(rows, horizon))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if (k + 1) % 1000 == 0:
            print(f"update {k + 1}: loss {running:.4f}  [{time.time() - start:.0f} s]", flush=True)
    policy.eval()
    return {"loss": running, "seconds": time.time() - start, "recorded_steps": len(steps.task)}


def demonstrations(subset: str, revision: str, root: str | None, device: str | torch.device) -> Steps:
    """The steps of a published ClawGrab subset, or of a local copy of the dataset in root."""
    return read_steps(data.load(subset, revision, root)[0], device)
