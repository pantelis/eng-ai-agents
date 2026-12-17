"""Ways to train a specialist of the claw machine.

Every recipe returns a new version and leaves the one it started from as it was. No recipe spends more
simulator steps than it was given.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from ..base import Specialist
from ..context import Context
from .expert import N_BINS, expert_action, from_tokens, to_tokens
from .machine import T_MAX, ClawGrab, Settings
from .pico_c import PicoC
from .pico_d import PicoD, PicoVLAD


TRAINING = 1 << 40  # added to the seeds of training machines, so that a test with the same seed gets other ones
SMALLEST_BATCH = 4  # collect() stops when fewer episodes than this fit in what is left


@dataclass
class Trained:
    """A new version and what it cost.

    Args:
        specialist: the new version.
        sim_steps: simulator steps that the recipe itself used. Demonstrations passed to clone() were paid for
            when they were collected.
        gradient_steps: cloning updates.
        history: progress records of the recipe.
    """

    specialist: Specialist
    sim_steps: int
    gradient_steps: int
    history: list[dict[str, float]] = field(default_factory=list)


@dataclass
class Demos:
    """Recorded steps with the expert's action at each one.

    Args:
        img: (N, 3, IMG, IMG) uint8 images.
        text: (N, L_TEXT) word ids.
        z: (N, 3) action tokens of the expert.
        episode: (N,) index of the episode.
        t: (N,) index of the step in its episode.
        delivered: (N,) bool, whether the episode delivered the named square.
        driven: (N,) bool, whether a specialist moved the claw while the expert only labeled.
        sim_steps: simulator steps used to record them, with the episodes that were left out.
    """

    img: np.ndarray
    text: np.ndarray
    z: np.ndarray
    episode: np.ndarray
    t: np.ndarray
    delivered: np.ndarray
    driven: np.ndarray
    sim_steps: int


def join(parts: list[Demos]) -> Demos:
    """One dataset from several, with new episode indices so that none repeats."""
    shift = np.cumsum([0] + [int(p.episode.max(initial=-1)) + 1 for p in parts[:-1]])
    arrays = {
        k: np.concatenate([getattr(p, k) for p in parts]) for k in ("img", "text", "z", "t", "delivered", "driven")
    }
    episode = np.concatenate([p.episode + s for p, s in zip(parts, shift, strict=True)])
    return Demos(**arrays, episode=episode, sim_steps=sum(p.sim_steps for p in parts))


def record(env: ClawGrab, seed: int, driver: Specialist | None) -> Demos:
    """Play one episode on every machine and record the expert's action at every step.

    Args:
        env: the machines, at the start of their episodes.
        seed: seed of the expert's aiming error and of the driver.
        driver: the specialist that moves the claw, or None for the expert.

    Returns:
        the steps of all episodes.
    """
    rng, alive, success, rows = np.random.default_rng([seed, 1]), np.ones(env.n, bool), np.zeros(env.n, bool), []
    if driver is not None:
        driver.start(seed)
    while alive.any():
        img, text = env.observe()
        z = to_tokens(expert_action(env, rng))
        a = from_tokens(z) if driver is None else driver.act(img, Context(task=text), alive)
        a[~alive] = 0
        i = np.flatnonzero(alive)
        rows.append((img[i], text[i], z[i], i, np.full(len(i), len(rows))))
        reward, done = env.step(a)
        success |= (reward > 0) & alive
        alive &= ~done
    img, text, z, episode, t = (np.concatenate([r[k] for r in rows]) for k in range(5))
    return Demos(img, text, z, episode, t, success[episode], np.full(len(z), driver is not None), len(z))


def collect(
    settings: Settings,
    steps: int,
    seed: int,
    *,
    keep_failures: bool = False,
    driver: Specialist | None = None,
    device: str | None = None,
) -> Demos:
    """Record episodes with the expert's actions.

    Args:
        settings: the simulated machines. A range varies them from machine to machine (domain randomization).
        steps: simulator steps to use at most. Failed episodes count too.
        seed: seed of the machines and of the expert.
        keep_failures: keep the episodes that did not deliver the named square.
        driver: a specialist that moves the claw while the expert only labels, as in DAgger.
        device: where the machines run.

    Returns:
        the recorded steps.
    """
    if steps < T_MAX:
        raise ValueError(f"steps must cover one episode of {T_MAX} steps, got {steps}")
    parts, left = [], steps
    while left >= T_MAX and (not parts or left // T_MAX >= SMALLEST_BATCH):
        env = ClawGrab(left // T_MAX, seed=TRAINING + seed + 100_003 * len(parts), settings=settings, device=device)
        parts.append(record(env, seed + 100_003 * len(parts), driver))
        left -= parts[-1].sim_steps
    data = join(parts)
    if keep_failures:
        return data
    kept = {k: getattr(data, k)[data.delivered] for k in ("img", "text", "z", "episode", "t", "delivered", "driven")}
    return replace(data, **kept)


def chunks(data: Demos, horizon: int) -> np.ndarray:
    """The next actions of the same episode at every step, in the units of PicoVLA-C.

    Past the end of an episode the moves are zero and the grip keeps its last value.

    Args:
        data: the recorded steps.
        horizon: actions per chunk, H.

    Returns:
        (N, H, 3) float32 actions in [-1, 1]: moves in units of MAX_STEP, and the grip as -1 (open) or 1 (closed).
    """
    x = np.concatenate([data.z[:, :2] * (2.0 / (N_BINS - 1)) - 1.0, 2.0 * data.z[:, 2:] - 1.0], 1).astype(np.float32)
    order = np.lexsort((data.t, data.episode))
    episode, n = data.episode[order], len(order)
    last = np.searchsorted(episode, episode, side="right") - 1  # last row of every row's episode
    want = np.arange(n)[:, None] + np.arange(horizon)
    out = x[order][np.minimum(want, last[:, None])]
    out[..., :2] = np.where((want <= last[:, None])[..., None], out[..., :2], 0.0)
    result = np.empty_like(out)
    result[order] = out
    return result


def labels(data: Demos, rows: np.ndarray, drop: float, generator: torch.Generator) -> torch.Tensor:
    """The label mistake of some steps, with a random share of the labels hidden.

    A network that sees hidden labels in training also works when no label is given. Steps that a specialist
    drove have no label: their episode may have failed, but the recorded action is the expert's correction.

    Args:
        data: the recorded steps.
        rows: (B,) indices of the steps.
        drop: share of the labels set to unknown.
        generator: CPU generator of the choice.

    Returns:
        (B,) int64 labels: 0 unknown, 1 no mistake, 2 mistake.
    """
    y = torch.as_tensor(np.where(data.driven[rows], 0, np.where(data.delivered[rows], 1, 2)), dtype=torch.int64)
    return torch.where(torch.rand(len(y), generator=generator) < drop, 0, y)


def _bc_loss(model: PicoVLAD, batch: tuple[torch.Tensor | None, ...], smoothing: float = 0.1) -> torch.Tensor:
    """Cross-entropy of the expert's tokens, with label smoothing on the two motion tokens.

    Args:
        model: the network.
        batch: images, word ids, tokens and the labels of mistake.
        smoothing: share of the target probability spread evenly over the bins of dx and of dz. The grip is not
            smoothed, because a wrong grip drops the carried square.

    Returns:
        the mean loss.
    """
    img, text, z, mistake = batch
    lp, logits = model.log_prob(model.context(img, text, mistake), z)
    lp_grip = F.log_softmax(logits[2], -1).gather(1, z[:, 2:]).squeeze(1)
    uniform = torch.stack([F.log_softmax(scores, -1).mean(-1) for scores in logits[:2]]).sum(0)
    return -((1 - smoothing) * (lp - lp_grip) + smoothing * uniform + lp_grip).mean()


def _new_version(start: Specialist, model: nn.Module, recipe: dict[str, Any], sim: int, gradient: int) -> Specialist:
    """The specialist around a newly trained network, with a card that records where it came from."""
    card = copy.deepcopy(start.card)
    card.parent, card.version = start.card.version, f"{start.card.version}+{recipe['name']}"
    card.recipe, card.working_range = recipe, {}
    card.cost = {"sim_steps": sim, "gradient_steps": gradient}
    return type(start)(model, card=card, **start.options)


def clone(
    start: Specialist,
    demos: list[Demos],
    steps: int,
    *,
    seed: int = 0,
    fresh: bool = False,
    lr: float = 5e-4,
    label_drop: float = 0.15,
) -> Trained:
    """Train a specialist to copy the expert.

    Args:
        start: the version to continue from.
        demos: the demonstrations; all their steps are used.
        steps: gradient steps of 128 samples.
        seed: seed of the batches, and of the weights if fresh.
        fresh: start from new weights instead of those of start.
        lr: peak learning rate of the one-cycle schedule.
        label_drop: share of the samples whose label mistake is hidden, for a network that reads it.

    Returns:
        the new version.
    """
    data = join(demos)
    if not len(data.z):
        raise ValueError("the demonstrations are empty")
    if isinstance(start, PicoC) and data.driven.any():
        raise TypeError("PicoC learns chunks of consecutive actions, which labels on driven episodes do not contain")
    torch.manual_seed(seed)
    device = start.device
    model = type(start).model_class(**start.model.config).to(device) if fresh else copy.deepcopy(start.model)
    target = chunks(data, model.horizon) if isinstance(start, PicoC) else data.z
    img, text, y = (torch.as_tensor(v, device=device) for v in (data.img, data.text, target))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = 0.1  # share of the steps in which the learning rate rises
    cycle = steps * warmup > 1  # a shorter schedule has no rise, so the rate stays constant
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=warmup) if cycle else None
    g, history, running = torch.Generator().manual_seed(seed), [], None
    labeled = "mistake" in start.card.context_fields
    model.train()
    for k in range(steps):
        j = torch.randint(len(y), (128,), generator=g).to(device)
        batch = (img[j].float() / 255, text[j], y[j])
        if isinstance(start, PicoC):
            loss = model.loss(*batch)
        else:
            mistake = labels(data, j.cpu().numpy(), label_drop, g).to(device) if labeled else None
            loss = _bc_loss(model, (*batch, mistake))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if k % max(1, steps // 20) == 0 or k == steps - 1:
            history.append({"gradient_steps": k + 1, "loss": running})
    recipe = {"name": "clone", "steps": steps, "seed": seed, "fresh": fresh, "labeled_steps": len(y)}
    if labeled:
        recipe["label_drop"] = label_drop
    return Trained(_new_version(start, model.eval(), recipe, data.sim_steps, steps), 0, steps, history)


def dagger(
    start: Specialist,
    settings: Settings,
    sim_steps: int,
    rounds: int,
    steps: int,
    *,
    seed: int = 0,
    device: str | None = None,
) -> Trained:
    """Clone the expert on the states that the specialist itself reaches.

    A third of the simulator steps go to the expert's own episodes. The rest are split over the rounds. In
    each round the current version drives while the expert labels, and a new version is cloned on everything
    so far, again from the weights of start.

    Args:
        start: the version that drives in the first round, a PicoD.
        settings: the simulated machines.
        sim_steps: simulator steps of all rounds together, at most.
        rounds: number of rounds.
        steps: gradient steps per round.
        seed: seed of the machines, the expert and the batches.
        device: where the machines run.

    Returns:
        the version of the last round.
    """
    if isinstance(start, PicoC):
        raise TypeError("DAgger labels single actions, and PicoC learns chunks of consecutive actions")
    if rounds < 1:
        raise ValueError(f"rounds must be at least 1, got {rounds}")
    data = [collect(settings, sim_steps // 3, 1000 * seed + 80, device=device)]
    current, history = start, []
    for k in range(rounds):
        share = (sim_steps - sum(d.sim_steps for d in data)) // (rounds - k)
        data.append(collect(settings, share, 1000 * seed + 81 + k, keep_failures=True, driver=current, device=device))
        history.append({"round": k + 1, "driver_delivery": _episode_rate(data[-1])})
        current = clone(start, data, steps, seed=seed).specialist
    used = sum(d.sim_steps for d in data)
    recipe = {"name": "dagger", "settings": asdict(settings), "rounds": rounds, "steps": steps, "seed": seed}
    return Trained(_new_version(start, current.model, recipe, used, rounds * steps), used, rounds * steps, history)


def _episode_rate(data: Demos) -> float:
    """Share of the recorded episodes that delivered the named square."""
    return float(data.delivered[data.t == 0].mean())


def _rl_model(start: Specialist, temp: float) -> PicoVLAD:
    """A copy of the network of start that samples at temperature temp; only PicoD has action probabilities."""
    if not isinstance(start, PicoD):
        raise TypeError(f"PPO and GRPO need action probabilities, which {type(start).__name__} does not have")
    model: PicoVLAD = copy.deepcopy(start.model)
    model.temp = temp
    return model


def _surrogate(lp: torch.Tensor, old: torch.Tensor, adv: torch.Tensor, clip: float) -> tuple[torch.Tensor, float]:
    """PPO's clipped objective.

    Args:
        lp: (B,) log-probabilities of the actions under the current policy.
        old: (B,) the same under the policy that collected them.
        adv: (B,) advantages.
        clip: clipping range of the ratio.

    Returns:
        the mean objective, and the approximate KL divergence from the old policy.
    """
    ratio = torch.exp(lp - old)
    kl = ((ratio - 1) - (lp - old)).mean().item()
    return torch.min(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv).mean(), kl


def _update(model: nn.Module, opt: torch.optim.Optimizer, loss: torch.Tensor) -> None:
    """One optimizer step with the gradient norm limited to 1."""
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()


def ppo(
    start: Specialist,
    settings: Settings,
    sim_steps: int,
    *,
    seed: int = 0,
    n_envs: int = 128,
    horizon: int = 64,
    gamma: float = 0.99,
    lam: float = 0.95,
    clip: float = 0.2,
    lr: float = 1e-5,
    epochs: int = 4,
    minibatch: int = 1024,
    critic_warmup: int = 5,
    temp: float = 0.5,
    max_kl: float = 0.01,
    device: str | None = None,
) -> Trained:
    """PPO with a reward of 1 for delivering the named square.

    The critic reads the summary vector with its gradient stopped, and learns alone in the first critic_warmup
    iterations.

    Args:
        start: the version to improve, a PicoD.
        settings: the simulated machines.
        sim_steps: simulator steps to use at most.
        seed: seed of the machines and of the samples.
        n_envs: machines that run in parallel.
        horizon: steps per iteration on each machine.
        gamma: discount factor.
        lam: parameter of generalized advantage estimation.
        clip: clipping range of the probability ratio.
        lr: learning rate.
        epochs: passes over each batch.
        minibatch: steps per update.
        critic_warmup: iterations in which only the critic learns.
        temp: sampling temperature of the policy that collects.
        max_kl: the epochs of an iteration stop once the approximate KL divergence exceeds this.
        device: where the machines run.

    Returns:
        the new version.
    """
    model, iterations = _rl_model(start, temp), sim_steps // (n_envs * horizon)
    if iterations <= critic_warmup:
        least = (critic_warmup + 1) * n_envs * horizon
        raise ValueError(f"sim_steps must be at least {least}, or only the critic learns; got {sim_steps}")
    torch.manual_seed(seed)
    dev, generator = start.device, torch.Generator().manual_seed(seed)
    env = ClawGrab(n_envs, seed=TRAINING + 2024 + seed, settings=settings, device=device)
    opt, history = torch.optim.AdamW(model.parameters(), lr=lr), []

    def look() -> tuple[torch.Tensor, torch.Tensor]:
        """The current observation as tensors; the images stay uint8 to save memory."""
        img, text = env.observe()
        return torch.as_tensor(img, device=dev), torch.as_tensor(text, device=dev)

    for it in range(iterations):
        rows: list[tuple[torch.Tensor, ...]] = []
        for _ in range(horizon):
            img, text = look()
            with torch.no_grad():
                h = model.context(img.float() / 255, text)
                z = model.act(h, greedy=False, generator=generator)
                lp, v = model.log_prob(h, z)[0], model.value(h).squeeze(1)
            reward, done = env.step(from_tokens(z.cpu().numpy()))
            ends = torch.as_tensor(done, device=dev, dtype=torch.float32)
            rows.append((img, text, z, lp, v, torch.as_tensor(reward, device=dev), ends))
            if done.any():
                env.reset(done)
        img, text = look()
        with torch.no_grad():
            v_next = model.value(model.context(img.float() / 255, text)).squeeze(1)
        adv, gae = torch.zeros(horizon, n_envs, device=dev), torch.zeros(n_envs, device=dev)
        for t in reversed(range(horizon)):  # generalized advantage estimation
            v, reward_t, ends = rows[t][4:]
            delta = reward_t + gamma * v_next * (1 - ends) - v
            gae = delta + gamma * lam * (1 - ends) * gae
            adv[t], v_next = gae, v
        ret = (adv + torch.stack([r[4] for r in rows])).flatten()
        a = adv.flatten()
        a = (a - a.mean()) / (a.std() + 1e-8)
        img_b, txt_b, z_b, lp_b = (torch.cat([r[k] for r in rows]) for k in range(4))
        kls: list[float] = []
        for _ in range(epochs):
            for j in torch.randperm(len(z_b), device=dev).split(minibatch):
                h = model.context(img_b[j].float() / 255, txt_b[j])
                objective, kl = _surrogate(model.log_prob(h, z_b[j])[0], lp_b[j], a[j], clip)
                kls.append(kl)
                value_loss = F.mse_loss(model.value(h.detach()).squeeze(1), ret[j])
                _update(model, opt, (0.0 if it < critic_warmup else -1.0) * objective + 0.5 * value_loss)
            if it >= critic_warmup and np.mean(kls[-8:]) > max_kl:
                break
        finished = torch.stack([r[6] for r in rows]).sum().item()
        delivered = torch.stack([r[5] for r in rows]).sum().item()
        history.append({"sim_steps": (it + 1) * horizon * n_envs, "delivery": delivered / max(finished, 1)})
    return _rl_result(
        start, model, "ppo", settings=settings, used=iterations * horizon * n_envs, seed=seed, history=history
    )


def grpo(
    start: Specialist,
    settings: Settings,
    sim_steps: int,
    *,
    group: int = 4,
    seed: int = 0,
    n_envs: int = 128,
    clip: float = 0.2,
    lr: float = 1e-5,
    epochs: int = 4,
    minibatch: int = 1024,
    temp: float = 0.5,
    max_kl: float = 0.01,
    device: str | None = None,
) -> Trained:
    """GRPO with a return of 1 for an episode that delivers the named square.

    Every iteration runs whole episodes in groups that share their machine and their start. The advantage of an
    episode is its return minus the mean of its group, divided by the group's standard deviation. A group whose
    episodes all end the same way has advantage 0.

    Args:
        start: the version to improve, a PicoD.
        settings: the simulated machines. Each group keeps its light, size and dynamics for the whole run.
        sim_steps: simulator steps to use at most; only running episodes count.
        group: episodes per start, G.
        seed: seed of the machines and of the samples.
        n_envs: episodes per iteration, a multiple of group.
        clip: clipping range of the probability ratio.
        lr: learning rate.
        epochs: passes over each batch.
        minibatch: steps per update.
        temp: sampling temperature of the policy that collects.
        max_kl: the epochs of an iteration stop once the approximate KL divergence exceeds this.
        device: where the machines run.

    Returns:
        the new version.
    """
    model = _rl_model(start, temp)
    if group < 2:  # noqa: PLR2004
        raise ValueError(f"group must be at least 2, because a single episode equals its own mean; got {group}")
    if sim_steps < n_envs * T_MAX:
        raise ValueError(f"sim_steps must be at least {n_envs * T_MAX}, one iteration, got {sim_steps}")
    torch.manual_seed(seed)
    dev, generator = start.device, torch.Generator().manual_seed(seed)
    env = ClawGrab(n_envs, seed=TRAINING + 7 + seed, settings=settings, group=group, device=device)
    opt, history, used = torch.optim.AdamW(model.parameters(), lr=lr), [], 0
    while used + n_envs * T_MAX <= sim_steps:
        env.reset(np.ones(n_envs, bool))
        alive, ret, rows = np.ones(n_envs, bool), np.zeros(n_envs, np.float32), []
        while alive.any():
            i = np.flatnonzero(alive)
            img, text = env.observe()
            img_i, text_i = torch.as_tensor(img[i], device=dev), torch.as_tensor(text[i], device=dev)
            with torch.no_grad():
                h = model.context(img_i.float() / 255, text_i)
                z = model.act(h, greedy=False, generator=generator)
                lp = model.log_prob(h, z)[0]
            rows.append((img_i, text_i, z, lp, torch.as_tensor(i, device=dev)))
            a = np.zeros((n_envs, 3), np.float32)
            a[i] = from_tokens(z.cpu().numpy())
            reward, done = env.step(a)
            ret += reward * alive
            used += len(i)
            alive &= ~done
        by_group = ret.reshape(-1, group)
        std = by_group.std(1, keepdims=True)
        score = np.where(std > 0, (by_group - by_group.mean(1, keepdims=True)) / (std + 1e-6), 0.0).reshape(-1)
        img_b, txt_b, z_b, lp_b, episode = (torch.cat([r[k] for r in rows]) for k in range(5))
        adv = torch.as_tensor(score, device=dev, dtype=torch.float32)[episode]
        kls: list[float] = []
        for _ in range(epochs if score.any() else 0):
            for j in torch.randperm(len(z_b), device=dev).split(minibatch):
                lp = model.log_prob(model.context(img_b[j].float() / 255, txt_b[j]), z_b[j])[0]
                objective, kl = _surrogate(lp, lp_b[j], adv[j], clip)
                kls.append(kl)
                _update(model, opt, -objective)
            if np.mean(kls[-8:]) > max_kl:
                break
        history.append({"sim_steps": used, "delivery": float(ret.mean()), "mixed_groups": float((std > 0).mean())})
    return _rl_result(start, model, "grpo", settings=settings, used=used, seed=seed, history=history, group=group)


def _rl_result(
    start: Specialist,
    model: PicoVLAD,
    name: str,
    *,
    settings: Settings,
    used: int,
    seed: int,
    history: list[dict[str, float]],
    **more: int,
) -> Trained:
    """The new version of an RL recipe, back at sampling temperature 1."""
    model.temp = 1.0
    recipe = {"name": name, "settings": asdict(settings), "seed": seed, **more}
    return Trained(_new_version(start, model.eval(), recipe, used, 0), used, 0, history)
