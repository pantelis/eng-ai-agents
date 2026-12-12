"""Shared simulator and helpers for the robot navigation sections.

The 2D TurtleBot3 simulator of Robot Navigation as an MDP (a 4 m room with four round
obstacles, unicycle motion with actuation noise, a 24-beam lidar, the progress reward) and
the network helpers that the deep RL sections share. Each section imports this module
instead of carrying its own copy, so all of them run the same environment.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import torch
import torch.nn as nn

FIG_GRAY = "#808080"
FIG_COLORS = ["#0072B2", "#D55E00", "#009E73", "#cb77a6", "#c28600", "#1d99e0", "#7f7f7f"]
BLUE, ORANGE, GREEN, PINK, GOLD = FIG_COLORS[:5]

V_MAX, W_MAX = 0.26, 1.82  # m/s, rad/s (Waffle limits)
RADIUS = 0.2  # m, robot footprint
DT = 0.2  # s, control period
N_BEAMS = 24
R_MIN, R_MAX = 0.12, 3.5  # m, lidar span
ARENA = 4.0  # m, side of the square room
GOAL_TOL = 0.25  # m
T_MAX = 200  # steps per episode (40 s)
OBS_DIM, ACT_DIM = N_BEAMS + 4, 2  # observation size, (v, omega)

# Obstacles: (x, y, radius) in meters
OBSTACLES = np.array(
    [
        [1.2, 1.3, 0.25],
        [2.8, 1.1, 0.20],
        [2.0, 2.4, 0.30],
        [3.0, 3.0, 0.20],
    ]
)


def ray_cast(x, y, angles):
    """Lidar range along each world-frame angle."""
    dx, dy = np.cos(angles), np.sin(angles)
    r = np.full(angles.shape, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for wall, d, p in (
            (0.0, dx, x),
            (ARENA, dx, x),
            (0.0, dy, y),
            (ARENA, dy, y),
        ):
            t = (wall - p) / d
            r = np.minimum(r, np.where(t > 0, t, np.inf))
    for cx, cy, rho in OBSTACLES:
        ox, oy = x - cx, y - cy
        b = ox * dx + oy * dy
        disc = b * b - (ox * ox + oy * oy - rho * rho)
        t = -b - np.sqrt(np.maximum(disc, 0.0))
        r = np.minimum(
            r, np.where((disc >= 0) & (t > 0), t, np.inf)
        )
    return np.clip(r, R_MIN, R_MAX)


def clearance(x, y):
    """Distance from a point to the nearest surface."""
    walls = min(x, ARENA - x, y, ARENA - y)
    centers = np.hypot(OBSTACLES[:, 0] - x, OBSTACLES[:, 1] - y)
    return min(walls, np.min(centers - OBSTACLES[:, 2]))


class NavEnv:
    """TurtleBot3 Waffle driving to a goal in a 4 m room."""

    def __init__(self, seed=0, noise=0.02, collision_cost=20.0):
        """Create the environment.

        Args:
            seed: seed for starts, goals and the motion noise of each episode.
            noise: standard deviation of the noise added to v and w at each step.
            collision_cost: penalty subtracted from the reward on a collision."""
        self.collision_cost = collision_cost
        # Starts and goals. Each reset also seeds that episode's noise,
        # so episode k is the same whatever the earlier episodes did.
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.beam_angles = np.linspace(
            -np.pi, np.pi, N_BEAMS, endpoint=False
        )

    def _free_point(self, margin):
        """Random point in the room at least `margin` meters from every wall and obstacle."""
        while True:
            p = self.rng.uniform(margin, ARENA - margin, size=2)
            if clearance(*p) > margin:
                return p

    def reset(self, start=None, goal=None):
        """Start a new episode.

        Args:
            start: pose (x, y, phi); if None, a random free pose at least 1.5 m from the goal.
            goal: goal position (x, y); if None, a random free point.

        Returns:
            The first observation, from observe()."""
        self.noise_rng = np.random.default_rng(self.rng.integers(2**63))
        if goal is None:
            goal = self._free_point(0.4)
        self.goal = np.array(goal, float)
        if start is None:
            while True:
                p = self._free_point(0.4)
                if np.hypot(*(p - self.goal)) > 1.5:
                    break
            start = (*p, self.rng.uniform(-np.pi, np.pi))
        self.pose = np.array(start, float)
        self.prev = np.zeros(2)
        self.t = 0
        self.dist = self.goal_distance()
        return self.observe()

    def goal_distance(self):
        """Distance from the robot's position to the goal, in meters."""
        return float(np.hypot(*(self.goal - self.pose[:2])))

    def goal_bearing(self):
        """Bearing of the goal relative to the robot's heading, wrapped to [-pi, pi]."""
        x, y, phi = self.pose
        g = np.arctan2(self.goal[1] - y, self.goal[0] - x) - phi
        return float(np.arctan2(np.sin(g), np.cos(g)))

    def scan(self):
        """The 24 lidar ranges from the current pose, one per beam angle relative to the heading."""
        x, y, phi = self.pose
        return ray_cast(x, y, phi + self.beam_angles)

    def observe(self):
        """The 28 numbers the agent receives."""
        return np.concatenate(
            [
                self.scan() / R_MAX,
                [
                    min(self.dist, R_MAX) / R_MAX,
                    self.goal_bearing() / np.pi,
                    self.prev[0] / V_MAX,
                    self.prev[1] / W_MAX,
                ],
            ]
        ).astype(np.float32)

    def step(self, v, w):
        """Apply the command (v, w) for one control period.

        The command is clipped to the robot's limits, and Gaussian noise is added
        before the unicycle update.

        Args:
            v: forward speed (m/s).
            w: turn rate (rad/s).

        Returns:
            (observation, reward, terminated, truncated, info), where info['event'] is
            'goal', 'collision', 'timeout' or None."""
        v = float(np.clip(v, 0.0, V_MAX))
        w = float(np.clip(w, -W_MAX, W_MAX))
        vn = v + self.noise * self.noise_rng.standard_normal()
        wn = w + self.noise * self.noise_rng.standard_normal()
        x, y, phi = self.pose
        x += vn * np.cos(phi) * DT
        y += vn * np.sin(phi) * DT
        phi = np.arctan2(
            np.sin(phi + wn * DT), np.cos(phi + wn * DT)
        )
        self.pose = np.array([x, y, phi])
        self.prev = np.array([v, w])
        self.t += 1
        d = self.goal_distance()
        progress, self.dist = self.dist - d, d
        r = 2.0 * progress - 0.05 * abs(w) / W_MAX - 0.01
        event, terminated = None, False
        if d < GOAL_TOL:
            r, event, terminated = r + 20.0, "goal", True
        elif clearance(x, y) < RADIUS:
            r -= self.collision_cost
            event, terminated = "collision", True
        truncated = not terminated and self.t >= T_MAX
        if truncated:
            event = "timeout"
        info = {"event": event}
        return self.observe(), r, terminated, truncated, info


def go_to_goal(env):
    """Hand-written policy: turn toward the goal and drive forward only when roughly facing it.

    Returns:
        The command (v, w)."""
    b = env.goal_bearing()
    v = V_MAX * max(0.0, np.cos(b))
    return v, float(np.clip(2.0 * b, -W_MAX, W_MAX))


def rollout(env, policy, start=None, goal=None):
    """Run one episode of policy from the given start and goal (random if None).

    Returns:
        (poses, rewards, info): the pose after every step, the rewards, and the
        info of the final step."""
    env.reset(start=start, goal=goal)
    poses, rewards = [env.pose.copy()], []
    while True:
        _, r, term, trunc, info = env.step(*policy(env))
        poses.append(env.pose.copy())
        rewards.append(r)
        if term or trunc:
            return np.array(poses), np.array(rewards), info


def success_rate(policy, n=300, seed=99):
    """Fractions of n random episodes that end at the goal, in a collision, or by timeout."""
    env = NavEnv(seed=seed)
    events = {"goal": 0, "collision": 0, "timeout": 0}
    for _ in range(n):
        *_, info = rollout(env, policy)
        events[info["event"]] += 1
    return {k: v / n for k, v in events.items()}


def draw_room(ax, env=None):
    """Draw the room's walls and obstacles, and the goal of env if given."""
    ax.add_patch(
        Rectangle(
            (0, 0), ARENA, ARENA, fill=False, ec=FIG_GRAY, lw=1.5
        )
    )
    for cx, cy, rho in OBSTACLES:
        ax.add_patch(
            Circle((cx, cy), rho, color=FIG_GRAY, alpha=0.5, lw=0)
        )
    if env is not None:
        ax.plot(*env.goal, marker="*", ms=16, color=GOLD, ls="")
    ax.set_xlim(-0.1, ARENA + 0.1)
    ax.set_ylim(-0.1, ARENA + 0.1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def draw_robot(ax, pose, color=BLUE):
    """Draw the robot's footprint at pose (x, y, phi), with a line along its heading."""
    x, y, phi = pose
    ax.add_patch(
        Circle((x, y), RADIUS, fill=False, ec=color, lw=1.5)
    )
    ax.plot(
        [x, x + RADIUS * np.cos(phi)],
        [y, y + RADIUS * np.sin(phi)],
        color=color,
        lw=1.5,
    )


def mlp(n_in, n_out, out=None):
    """Two hidden layers of 256 ReLU units.

    Args:
        n_in: input size.
        n_out: output size.
        out: optional final activation module, for example nn.Tanh() for an actor.

    Returns:
        An nn.Sequential network.
    """
    layers = [
        nn.Linear(n_in, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, n_out),
    ]
    return nn.Sequential(*layers, *([out] if out else []))


class ReplayBuffer:
    """Circular buffer of transitions (o, a, r, o', terminated) for off-policy learning.

    Args:
        size: capacity; the oldest transitions are overwritten first.
        act_dim: size of the stored action, 2 for (v, omega) and 1 for a discrete action index.
    """

    def __init__(self, size=200_000, act_dim=None):
        self.o = np.zeros((size, OBS_DIM), np.float32)
        self.a = np.zeros((size, ACT_DIM if act_dim is None else act_dim), np.float32)
        self.r = np.zeros(size, np.float32)
        self.o2 = np.zeros((size, OBS_DIM), np.float32)
        self.term = np.zeros(size, np.float32)
        self.size, self.i, self.n = size, 0, 0

    def add(self, o, a, r, o2, term):
        """Store one transition, overwriting the oldest when the buffer is full."""
        k = self.i
        self.o[k], self.a[k], self.r[k] = o, a, r
        self.o2[k], self.term[k] = o2, term
        self.i = (k + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch, rng):
        """Return a uniformly sampled minibatch as five tensors (o, a, r, o', terminated)."""
        idx = rng.integers(0, self.n, batch)
        return [
            torch.as_tensor(x[idx])
            for x in (self.o, self.a, self.r, self.o2, self.term)
        ]


def soft_update(net, target, tau):
    """Move each target parameter a fraction tau toward the trained network's: w' <- (1 - tau) w' + tau w."""
    with torch.no_grad():
        for p, pt in zip(net.parameters(), target.parameters()):
            pt.mul_(1 - tau).add_(tau * p)


def to_command(a):
    """Rescale an actor output in [-1, 1]^2 to (v, omega)."""
    return (a[0] + 1) / 2 * V_MAX, a[1] * W_MAX


def actor_policy(actor):
    """Wrap a trained actor as a policy for rollout()."""

    def policy(env):
        with torch.no_grad():
            a = actor(torch.as_tensor(env.observe())).numpy()
        return to_command(a)

    return policy


def evaluate(
    actor, critic, n=50, seed=123, gamma=0.99, horizon=1000,
    env_kwargs=None,
):
    """Greedy success rate, the critic's estimate of the
    start-state value, and the return actually obtained.

    The critic bootstraps through the timeout, so the return
    keeps summing rewards past it, until a goal, a collision or
    `horizon` steps (gamma**1000 < 1e-4). Success counts only
    goals reached before the timeout."""
    env = NavEnv(seed=seed, **(env_kwargs or {}))
    goals, q_est, returns = 0, [], []
    for _ in range(n):
        o = env.reset()
        with torch.no_grad():
            s = torch.as_tensor(o)[None]
            q_est.append(
                critic(torch.cat([s, actor(s)], 1)).item()
            )
        G, k, event = 0.0, 0, None
        while k < horizon:
            with torch.no_grad():
                a = actor(torch.as_tensor(o)).numpy()
            o, r, term, trunc, info = env.step(*to_command(a))
            G, k = G + gamma**k * r, k + 1
            if event is None and (term or trunc):
                event = info["event"]
            if term:
                break
        goals += event == "goal"
        returns.append(G)
    return goals / n, np.mean(q_est), np.mean(returns)
