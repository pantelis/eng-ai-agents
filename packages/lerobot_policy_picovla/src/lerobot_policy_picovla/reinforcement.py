"""PPO and GRPO fine-tuning of PicoVLA-D in ClawGrab, with a reward of 1 for delivering the named square.

Both follow the book pages, with two changes for ClawGrab v6. Every episode runs a layout of the train
split that neither the demonstrations nor another training seed use. And progress is measured on the
validation layouts, so the test layouts stay unseen until the final evaluation. This module needs the
clawgrab package.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from clawgrab.env import ClawGrab
from clawgrab.evalsets import SIZES
from clawgrab.layout import EpisodeSpec, sample_episode
from clawgrab.seeds import episode_seed
from lerobot.utils.constants import OBS_IMAGE
from torch import nn

from .common import PicoVLAPolicy
from .modeling_picovla_d import PicoVLADPolicy


FIRST_INDEX = 1_000_000  # the demonstrations use the train episodes 0 to 3999
INDICES_PER_SEED = 1_000_000


class Layouts:
    """New training episodes, one after another, for one training seed.

    Args:
        seed: the training seed. Every seed has its own range of train indices.
    """

    def __init__(self, seed: int) -> None:
        self.next, self.end = FIRST_INDEX + seed * INDICES_PER_SEED, FIRST_INDEX + (seed + 1) * INDICES_PER_SEED

    def take(self) -> int:
        """The next unused train index."""
        if self.next >= self.end:
            raise RuntimeError("this seed has used all of its training episodes")
        self.next += 1
        return self.next - 1

    def episodes(self, n: int) -> list[EpisodeSpec]:
        """n new episodes from the reference start."""
        return [sample_episode("train", self.take()) for _ in range(n)]

    def groups(self, n: int, group: int) -> list[EpisodeSpec]:
        """n new episodes in groups that share their layout and have their own luck.

        An episode's seed fixes its catches and slips. So the members of a group get different seeds: with the
        same one, equal actions would always end the same way.
        """
        out = []
        for leader in self.episodes(n // group):
            out.append(leader)
            out += [replace(leader, seed=int(episode_seed("train", self.take()))) for _ in range(group - 1)]
        return out


class TrainingClaw(ClawGrab):
    """ClawGrab whose slots can start new episodes. The base class restarts the same episode on a reset."""

    def renew(self, slots: np.ndarray, specs: list[EpisodeSpec]) -> None:
        """Start the episodes specs in the slots.

        Args:
            slots: (k,) indices of the slots.
            specs: k episodes.
        """
        mask = np.zeros(self.n, bool)
        for i, spec in zip(slots, specs, strict=True):
            self.specs[i], self.seeds[i], mask[i] = spec, spec.seed, True
        self.reset(mask)


@dataclass
class RLSettings:
    """Settings that PPO and GRPO share.

    Args:
        max_steps: simulator steps to train for. PPO rounds down to whole iterations. GRPO counts the steps of running
            episodes and finishes the iteration in which it reaches the number.
        n_envs: machines that run in parallel.
        clip: clipping range of the probability ratio.
        lr: learning rate.
        epochs: passes over each batch.
        minibatch: steps per update.
        temp: sampling temperature of the policy that collects.
        max_kl: the epochs of an iteration stop once the approximate KL divergence exceeds this.
        eval_every: iterations between two measurements on the validation layouts.
    """

    max_steps: int = 400_000
    n_envs: int = 128
    clip: float = 0.2
    lr: float = 1e-5
    epochs: int = 4
    minibatch: int = 1024
    temp: float = 0.5
    max_kl: float = 0.01
    eval_every: int = 8


@dataclass
class PPOSettings(RLSettings):
    """Settings of PPO.

    Args:
        horizon: steps per iteration on each machine.
        gamma: discount factor.
        lam: parameter of generalized advantage estimation.
        critic_warmup: iterations in which only the critic learns.
    """

    horizon: int = 64
    gamma: float = 0.99
    lam: float = 0.95
    critic_warmup: int = 5


@dataclass
class GRPOSettings(RLSettings):
    """Settings of GRPO.

    Args:
        group: episodes per layout, G.
    """

    group: int = 4


def look(env: ClawGrab, policy: PicoVLAPolicy) -> tuple[torch.Tensor, torch.Tensor]:
    """The current observation as uint8 images, as LeRobot's evaluation gives them, and word ids."""
    img, text = env.observe()
    device = policy.config.device
    pixels = (torch.as_tensor(img, device=device) * 255).round().to(torch.uint8)
    return pixels, torch.as_tensor(text, device=device)


@torch.no_grad()
def delivery(policy: PicoVLAPolicy, split: str = "validation", random_start: bool = False) -> float:
    """Share of the layouts of an evaluation set in which the policy delivers the named square.

    Args:
        policy: any PicoVLA policy.
        split: "validation" or "test".
        random_start: start the claw at the random start of each layout.

    Returns:
        the delivery rate.
    """
    specs = [sample_episode(split, i, random_start) for i in range(SIZES[split])]
    env = ClawGrab(specs, as_torch=True, device=torch.device(policy.config.device).type)
    vocabulary = policy.config.vocabulary
    text = env.observe()[1]
    task = [" ".join(vocabulary[w] for w in ids if w) for ids in text]
    policy.reset()
    while not env.done.all():
        img, _ = look(env, policy)
        env.step(policy.select_action({OBS_IMAGE: img.float() / 255, "task": task}).cpu().numpy())
    policy.reset()
    return float((env.end_reason == "delivered").mean())


def log_prob(policy: PicoVLADPolicy, h: torch.Tensor, z: torch.Tensor, temp: float) -> torch.Tensor:
    """Log-probability (B,) of the action tokens z (B, 3) under softmax(scores / temp)."""
    scores = policy.model.logits(h, z)
    return torch.stack([-F.cross_entropy(s / temp, z[:, j], reduction="none") for j, s in enumerate(scores)]).sum(0)


def surrogate(lp: torch.Tensor, old: torch.Tensor, adv: torch.Tensor, clip: float) -> tuple[torch.Tensor, float]:
    """PPO's clipped objective, and the approximate KL divergence from the policy that collected."""
    ratio = torch.exp(lp - old)
    kl = ((ratio - 1) - (lp - old)).mean().item()
    return torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean(), kl


def update(policy: nn.Module, opt: torch.optim.Optimizer, loss: torch.Tensor) -> None:
    """One optimizer step with the gradient norm limited to 1."""
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()


@torch.no_grad()
def sample(
    policy: PicoVLADPolicy, img: torch.Tensor, text: torch.Tensor, temp: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Summary vectors, sampled action tokens and their log-probabilities for uint8 images and word ids."""
    h = policy.model.context(img.float() / 255, text)
    z = policy.model.act(h, greedy=False, temperature=temp)
    return h, z, log_prob(policy, h, z, temp)


def ppo(policy: PicoVLADPolicy, settings: PPOSettings, seed: int) -> list[dict[str, float]]:
    """Fine-tune a policy in place by PPO.

    The critic reads the summary vector with its gradient stopped, and learns alone in the first critic_warmup
    iterations.

    Args:
        policy: the policy to improve.
        settings: the settings.
        seed: seed of the layouts, the samples and the minibatches.

    Returns:
        the measurements: sim_steps, seconds, rollout_delivery (sampled policy, training layouts), validation_delivery
        (greedy policy) and approx_kl.
    """
    s, dev = settings, policy.config.device
    iterations = s.max_steps // (s.n_envs * s.horizon)
    if iterations <= s.critic_warmup:
        raise ValueError(f"max_steps must cover more than {s.critic_warmup} iterations, or only the critic learns")
    torch.manual_seed(seed)
    layouts = Layouts(seed)
    env = TrainingClaw(layouts.episodes(s.n_envs), as_torch=True, device=torch.device(dev).type)
    opt = torch.optim.AdamW(policy.parameters(), lr=s.lr)
    model, history, start = policy.model, [_row(0, 0.0, float("nan"), delivery(policy), float("nan"))], time.time()
    for it in range(iterations):
        rows: list[tuple[torch.Tensor, ...]] = []
        for _ in range(s.horizon):
            img, text = look(env, policy)
            h, z, lp = sample(policy, img, text, s.temp)
            with torch.no_grad():
                v = model.value(h).squeeze(1)
            result = env.step(policy.actions(z).cpu().numpy())
            ends = torch.as_tensor(result.done, device=dev, dtype=torch.float32)
            rows.append((img, text, z, lp, v, torch.as_tensor(result.reward, device=dev), ends))
            finished = np.flatnonzero(result.done)
            if len(finished):
                env.renew(finished, layouts.episodes(len(finished)))
        img, text = look(env, policy)
        with torch.no_grad():
            v_next = model.value(model.context(img.float() / 255, text)).squeeze(1)
        adv, gae = torch.zeros(s.horizon, s.n_envs, device=dev), torch.zeros(s.n_envs, device=dev)
        for t in reversed(range(s.horizon)):  # generalized advantage estimation
            v, reward, ends = rows[t][4:]
            delta = reward + s.gamma * v_next * (1 - ends) - v
            gae = delta + s.gamma * s.lam * (1 - ends) * gae
            adv[t], v_next = gae, v
        ret = (adv + torch.stack([r[4] for r in rows])).flatten()
        a = adv.flatten()
        a = (a - a.mean()) / (a.std() + 1e-8)
        img_b, txt_b, z_b, lp_b = (torch.cat([r[k] for r in rows]) for k in range(4))
        learns, kls = it >= s.critic_warmup, []
        for _ in range(s.epochs):
            for j in torch.randperm(len(z_b), device=dev).split(s.minibatch):
                h = model.context(img_b[j].float() / 255, txt_b[j])
                objective, kl = surrogate(log_prob(policy, h, z_b[j], s.temp), lp_b[j], a[j], s.clip)
                kls.append(kl)
                value_loss = F.mse_loss(model.value(h.detach()).squeeze(1), ret[j])
                update(policy, opt, (-1.0 if learns else 0.0) * objective + 0.5 * value_loss)
            if learns and np.mean(kls[-8:]) > s.max_kl:
                break
        if (it + 1) % s.eval_every == 0 or it + 1 == iterations:
            finished_n = torch.stack([r[6] for r in rows]).sum().item()
            rollout = torch.stack([r[5] for r in rows]).sum().item() / max(finished_n, 1)
            steps = (it + 1) * s.horizon * s.n_envs
            history.append(_row(steps, time.time() - start, rollout, delivery(policy), float(np.mean(kls))))
    return history


def grpo(policy: PicoVLADPolicy, settings: GRPOSettings, seed: int) -> list[dict[str, float]]:
    """Fine-tune a policy in place by GRPO.

    Every iteration runs whole episodes in groups that share their layout. The advantage of an episode is its return
    minus the mean of its group, divided by the group's standard deviation. A group whose episodes all end the
    same way has advantage 0.

    Args:
        policy: the policy to improve.
        settings: the settings.
        seed: seed of the layouts, the samples and the minibatches.

    Returns:
        the measurements of ppo(), with all_delivered_share and all_failed_share: the shares of groups with advantage 0
        since the last measurement.
    """
    s, dev = settings, policy.config.device
    if s.group < 2 or s.n_envs % s.group:  # noqa: PLR2004
        raise ValueError(f"group must be at least 2 and divide n_envs, got {s.group} and {s.n_envs}")
    torch.manual_seed(seed)
    layouts = Layouts(seed)
    env = TrainingClaw(layouts.groups(s.n_envs, s.group), as_torch=True, device=torch.device(dev).type)
    opt = torch.optim.AdamW(policy.parameters(), lr=s.lr)
    history, start = [_row(0, 0.0, float("nan"), delivery(policy), float("nan"))], time.time()
    used, it, same = 0, 0, []
    while used < s.max_steps:
        if it:
            env.renew(np.arange(s.n_envs), layouts.groups(s.n_envs, s.group))
        rows: list[tuple[torch.Tensor, ...]] = []
        while not env.done.all():
            alive = np.flatnonzero(~env.done)
            i = torch.as_tensor(alive, device=dev)
            img, text = (x[i] for x in look(env, policy))
            _, z, lp = sample(policy, img, text, s.temp)
            rows.append((img, text, z, lp, i))
            action = np.zeros((s.n_envs, 3), np.float32)
            action[alive] = policy.actions(z).cpu().numpy()
            env.step(action)
            used += len(alive)
        ret = (env.end_reason == "delivered").astype(np.float32).reshape(-1, s.group)
        std = ret.std(1, keepdims=True)
        adv_ep = np.where(std > 0, (ret - ret.mean(1, keepdims=True)) / (std + 1e-6), 0.0).reshape(-1)
        same.append((ret.min(1).mean(), 1 - ret.max(1).mean()))
        img_b, txt_b, z_b, lp_b, episode = (torch.cat([r[k] for r in rows]) for k in range(5))
        a = torch.as_tensor(adv_ep, device=dev, dtype=torch.float32)[episode]
        kls: list[float] = []
        # without a signal there is no update: AdamW would still move the weights by its momentum and weight decay
        for _ in range(s.epochs if adv_ep.any() else 0):
            for j in torch.randperm(len(z_b), device=dev).split(s.minibatch):
                h = policy.model.context(img_b[j].float() / 255, txt_b[j])
                objective, kl = surrogate(log_prob(policy, h, z_b[j], s.temp), lp_b[j], a[j], s.clip)
                kls.append(kl)
                update(policy, opt, -objective)
            if np.mean(kls[-8:]) > s.max_kl:
                break
        it += 1
        if it % s.eval_every == 0 or used >= s.max_steps:
            row = _row(
                used,
                time.time() - start,
                float(ret.mean()),
                delivery(policy),
                float(np.mean(kls)) if kls else float("nan"),
            )
            delivered, failed = np.mean(same, 0)
            history.append({**row, "all_delivered_share": float(delivered), "all_failed_share": float(failed)})
            same = []
    return history


def _row(sim_steps: int, seconds: float, rollout: float, validation: float, kl: float) -> dict[str, float]:
    """One measurement, also printed."""
    print(f"{sim_steps:8} steps: rollout {rollout:.2f}, validation {validation:.3f}, KL {kl:.4f}", flush=True)
    return {
        "sim_steps": sim_steps,
        "seconds": seconds,
        "rollout_delivery": rollout,
        "validation_delivery": validation,
        "approx_kl": kl,
    }
