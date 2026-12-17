"""The claw machine: three colored squares, a claw that slips, and settings that change the machine.

The physics runs in Newton, as parallel worlds. Positions are in units of the machine's width: x runs from
0 at the left to 1 at the right, and z is the height above the floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import numpy as np
import torch
import warp as wp


wp.config.log_level = wp.LOG_WARNING
wp.config.quiet = True

COLOR_NAMES = ["red", "green", "blue"]
COLOR_RGB = np.array([[0.835, 0.369, 0.0], [0.0, 0.62, 0.451], [0.0, 0.447, 0.698]], dtype=np.float32)
TEMPLATES = ["grab the {} square", "get the {} one", "pick up the {} block"]
VOCAB = ["<pad>", *sorted({w for t in TEMPLATES for w in t.format("x").split() if w != "x"} | set(COLOR_NAMES))]
WORD_ID = {w: i for i, w in enumerate(VOCAB)}
L_TEXT = 5  # instruction length in words, padded
IMG = 64  # image side in pixels
MAX_STEP = 0.05  # largest claw move per step along each axis
SIDE = 0.08  # side of a square on the usual machine
HALF = SIDE / 2
FLOOR_HEIGHT = 0.02
CHUTE_HEIGHT = 0.12
MIN_GAP = 0.14  # smallest distance between the centers of two squares in a new layout
GRASP_HEIGHT = 0.02  # a closing claw can catch a square whose top is this close
CLOSED = 0.5  # a grip above this closes the claw
CHUTE_X = 0.15  # the chute opening spans 0 <= x < CHUTE_X
START = np.array([0.07, 0.9], dtype=np.float32)  # the usual start of the claw, above the chute
START_LOW, START_HIGH = [0.2, 0.35], [0.95, 0.9]  # corners of the box of random claw starts
T_MAX = 60  # step limit of an episode: a clean grab and delivery takes about 48
CATCH_WIDTH = 0.03  # catch probability exp(-(offset / CATCH_WIDTH)^2)
SLIP_BASE, SLIP_GAIN = 0.002, 0.01  # slip probability per carried step: SLIP_BASE + SLIP_GAIN (offset / 0.02)^2
CONTROL_DT = 0.1  # seconds of physics per control step
SUBSTEPS = 16  # physics substeps per control step (even, so the double buffer ends where it started)

_LIMITS = {"position": (0.0, 1.0), "light": (-1.5, 1.5), "size": (-1.5, 1.5), "dynamics": (-1.5, 1.5)}


def tokenize(color: int, template: int) -> list[int]:
    """Word ids of one instruction, padded with 0 to L_TEXT words.

    Args:
        color: index in COLOR_NAMES.
        template: index in TEMPLATES.

    Returns:
        L_TEXT word ids.
    """
    words = TEMPLATES[template].format(COLOR_NAMES[color]).split()
    return [WORD_ID[w] for w in words] + [0] * (L_TEXT - len(words))


TEXT_TABLE = np.array([[tokenize(c, t) for t in range(len(TEMPLATES))] for c in range(3)])


@dataclass(frozen=True)
class Settings:
    """What differs from the usual machine.

    Each group is a range (low, high) of a random number u, drawn uniformly. (0, 0) is the usual machine, and
    low == high is one fixed change. The magnitude 1 is the largest change that the pages train on.

    Args:
        position: share of the way from the usual claw start to a random point, drawn in every episode.
        light: brightness 1 - 0.5 |u|, times a tint 1 + 0.1 u with its own u for red, green and blue.
        size: half-side of the squares, HALF (1 + 0.25 u).
        dynamics: slip rate 1 + 2 |u|, claw speed 1 - 0.1 |u|, share of the last move carried over 0.3 |u|.
        stacked: share of the episodes, among those that vary the position, with the named square on another one.
        usual_share: share of the episodes that keep the usual start even when position varies.
    """

    position: tuple[float, float] = (0.0, 0.0)
    light: tuple[float, float] = (0.0, 0.0)
    size: tuple[float, float] = (0.0, 0.0)
    dynamics: tuple[float, float] = (0.0, 0.0)
    stacked: float = 0.0
    usual_share: float = 0.0

    def __post_init__(self) -> None:
        """Check every range against its limits."""
        for name, (least, most) in _LIMITS.items():
            low, high = getattr(self, name)
            if not least <= low <= high <= most:
                raise ValueError(
                    f"{name} must be (low, high) with {least} <= low <= high <= {most}, got {(low, high)}"
                )
            object.__setattr__(self, name, (float(low), float(high)))
        for name in ("stacked", "usual_share"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {getattr(self, name)}")


USUAL = Settings()


def render(
    sq: np.ndarray, claw: np.ndarray, closed: np.ndarray, half: np.ndarray, light: torch.Tensor
) -> torch.Tensor:
    """Front-view images of n machines, drawn from the positions.

    Args:
        sq: (n, 3, 2) bottom-centers of the squares; x < 0 means the square is gone.
        claw: (n, 2) positions of the claw tip.
        closed: (n,) bool, claw closed.
        half: (n,) half-sides of the squares.
        light: (n, 3) factors of the red, green and blue channels, on the device that draws.

    Returns:
        (n, 3, IMG, IMG) uint8 images on the device of light.
    """
    n, dev, px = len(claw), light.device, 1.0 / IMG

    def column(x: np.ndarray) -> torch.Tensor:
        """One value per machine, shaped (n, 1, 1) to broadcast over pixels."""
        return torch.as_tensor(x, device=dev)[:, None, None]

    def paint(img: torch.Tensor, mask: torch.Tensor, color: torch.Tensor | float) -> torch.Tensor:
        """Set the pixels of mask to color."""
        return torch.where(mask[:, None], torch.as_tensor(color, device=dev, dtype=torch.float32), img)

    c = (torch.arange(IMG, device=dev, dtype=torch.float32) + 0.5) / IMG
    gx = c[None, None, :].expand(n, IMG, IMG)  # x of every pixel
    gz = (1 - c)[None, :, None].expand(n, IMG, IMG)  # z of every pixel, up
    img = torch.full((n, 3, IMG, IMG), 0.86, device=dev)
    img = paint(img, gz < FLOOR_HEIGHT, 0.55)
    img = paint(img, (gx < CHUTE_X) & (gz < CHUTE_HEIGHT), 0.3)
    h = column(half)
    for k in range(3):
        x, z = column(sq[:, k, 0]), column(sq[:, k, 1])
        inside = (torch.abs(gx - x) < h) & (gz >= z) & (gz < z + 2 * h)
        img = paint(img, inside, torch.as_tensor(COLOR_RGB[k])[None, :, None, None])
    x, z = column(claw[:, 0]), column(claw[:, 1])
    spread = torch.where(column(closed), 2.0, 4.0) * px
    cable = (torch.abs(gx - x) < 0.6 * px) & (gz > z + 0.05)
    body = (torch.abs(gx - x) < 4 * px) & (gz > z + 0.035) & (gz <= z + 0.05)
    prongs = (torch.abs(torch.abs(gx - x) - spread) < 0.6 * px) & (gz > z) & (gz <= z + 0.05)
    img = paint(img, cable | body | prongs, 0.12) * light[:, :, None, None]
    return (img.clamp(0, 1) * 255).round().to(torch.uint8)


class ClawGrab:
    """A batch of n claw machines, simulated as parallel worlds.

    The squares are rigid boxes with gravity and contact. The claw is a point moved by the gantry. A caught
    square follows the claw until it is released or slips. A square released over the chute is delivered.

    Args:
        n: number of machines, a multiple of group.
        seed: seed of the layouts, of the settings and of the grasp rule.
        settings: what differs from the usual machine. Light, size and dynamics are drawn once per machine, and
            the claw start once per episode.
        group: machines per group. All machines of a group share their settings, layout, claw start and
            instruction. The grasp rule still draws its random numbers per machine.
        device: "cuda" or "cpu"; by default the GPU when there is one.
    """

    def __init__(
        self, n: int, seed: int = 0, settings: Settings = USUAL, group: int = 1, device: str | None = None
    ) -> None:
        if n < 1 or n % group:
            raise ValueError(f"n must be a positive multiple of group {group}, got {n}")
        self.n, self.settings, self.group = n, settings, group
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)  # layouts and grasp rule
        self.settings_rng = np.random.default_rng(seed + 10_000)
        self._leader = (np.arange(n) // group) * group  # first machine of every machine's group
        self._draw_settings()
        self._build_physics()
        self.claw = np.zeros((n, 2), np.float32)
        self.closed = np.zeros(n, bool)
        self.held = np.full(n, -1)  # index of the held square, -1 for none
        self.gone = np.zeros((n, 3), bool)  # delivered squares, removed from the machine
        self.offset = np.zeros(n, np.float32)  # claw x minus square x at the catch
        self.target = np.zeros(n, int)  # index of the named square
        self.template = np.zeros(n, int)
        self.t = np.zeros(n, int)
        self.misses, self.slips, self.drops = (np.zeros(n, int) for _ in range(3))
        self.wrong = np.zeros(n, bool)  # delivered a square that was not named
        self.sq = np.zeros((n, 3, 2), np.float32)
        self.prev = np.zeros((n, 2), np.float32)  # last move, part of which carries over
        self.aim = np.full(n, np.nan, np.float32)  # the expert's aiming error, see expert_action
        self.reset(np.ones(n, bool))

    def _u(self, group_name: str, width: int = 1) -> np.ndarray:
        """Random numbers u of one settings group, (n, width), equal within every group of machines."""
        low, high = getattr(self.settings, group_name)
        return self.settings_rng.uniform(low, high, (self.n, width))[self._leader]

    def _draw_settings(self) -> None:
        """Draw the light, the size and the dynamics of every machine."""
        light = (1 - 0.5 * np.abs(self._u("light"))) * (1 + 0.1 * self._u("light", 3))
        self.light = torch.as_tensor(light.astype(np.float32), device=self.device)
        self.half = (HALF * (1 + 0.25 * self._u("size")[:, 0])).astype(np.float32)
        self.slip = 1 + 2 * np.abs(self._u("dynamics")[:, 0])
        self.gain = 1 - 0.1 * np.abs(self._u("dynamics")[:, 0])
        self.lag = 0.3 * np.abs(self._u("dynamics")[:, 0])

    # -- physics ----------------------------------------------------------------------------------
    def _build_physics(self) -> None:
        """Create the parallel worlds, with the boxes of every machine at their own size."""
        n = self.n
        world = newton.ModelBuilder()
        box = newton.ModelBuilder.ShapeConfig(density=200.0, mu=0.6)
        for k in range(3):
            pose = wp.transform(p=wp.vec3(0.3 + 0.2 * k, 0.0, HALF), q=wp.quat_identity())
            body = world.add_body(xform=pose, label=f"square{k}")
            world.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=box)
        builder = newton.ModelBuilder()
        builder.replicate(world, n)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
        self.model = builder.finalize(device=self.device)
        scale, body = self.model.shape_scale.numpy(), self.model.shape_body.numpy()
        boxes = body >= 0
        scale[boxes] = self.half[body[boxes] // 3][:, None]
        self.model.shape_scale.assign(scale)
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=4)
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.collision = newton.CollisionPipeline(self.model, rigid_contact_max=48 * n)
        self.contacts = self.collision.contacts()
        self.flags = np.full(3 * n, int(newton.BodyFlags.DYNAMIC), np.int32)
        self._graph, self._warm = None, False
        self._q = self.state.body_q.numpy().reshape(n, 3, 7)
        self._touched = np.zeros((n, 3), bool)  # boxes moved by hand this step

    def _advance(self) -> None:
        """Advance the physics by CONTROL_DT in SUBSTEPS substeps."""
        for _ in range(SUBSTEPS):
            self.state.clear_forces()
            self.collision.collide(self.state, self.contacts)
            self.solver.step(self.state, self.next_state, self.control, self.contacts, CONTROL_DT / SUBSTEPS)
            self.state, self.next_state = self.next_state, self.state

    def _simulate(self) -> None:
        """Advance one control step, on the GPU through a captured graph."""
        if self.device == "cpu" or not self._warm:
            self._warm = True  # the first call compiles the kernels outside a capture
            self._advance()
            return
        if self._graph is None:
            with wp.ScopedCapture(device=self.device) as capture:
                self._advance()
            self._graph = capture.graph
        wp.capture_launch(self._graph)

    def _push(self, flags_changed: bool) -> None:
        """Write the box poses to the simulator, with zero velocity for every box moved by hand."""
        self.state.body_q.assign(self._q.reshape(-1, 7))
        if self._touched.any():
            qd = self.state.body_qd.numpy().reshape(self.n, 3, 6)
            qd[self._touched] = 0.0
            self.state.body_qd.assign(qd.reshape(-1, 6))
            self._touched[:] = False
        if flags_changed:
            self.model.body_flags.assign(self.flags)
            self.solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    def _pull(self) -> None:
        """Read the box poses from the simulator and update sq, the bottom-centers."""
        self._q = self.state.body_q.numpy().reshape(self.n, 3, 7)
        self.sq[..., 0] = np.where(self.gone, -1.0, self._q[..., 0])
        self.sq[..., 1] = np.where(self.gone, 0.0, self._q[..., 2] - self.half[:, None])

    def _set_flag(self, i: int, k: int, kinematic: bool) -> bool:
        """Mark box k of machine i as moved by hand or by physics; returns True if that changed."""
        flag = int(newton.BodyFlags.KINEMATIC if kinematic else newton.BodyFlags.DYNAMIC)
        j = 3 * i + k
        changed = self.flags[j] != flag
        self.flags[j] = flag
        return bool(changed)

    # -- episodes ---------------------------------------------------------------------------------
    def reset(self, mask: np.ndarray) -> None:
        """Start new episodes.

        Args:
            mask: (n,) bool, the machines that start again. With groups, all machines must start together.
        """
        mask = np.asarray(mask, bool)
        if self.group > 1 and not mask.all():
            raise ValueError("machines in a group share their layout, so all of them must reset together")
        self._pull()
        chosen, changed = np.flatnonzero(mask), False
        for i in chosen:
            while True:
                x = self.rng.uniform(0.25, 0.92, 3)
                if np.abs(x[:, None] - x[None] + 2 * np.eye(3)).min() > MIN_GAP:
                    break
            self._q[i] = 0.0
            self._q[i, :, 0], self._q[i, :, 2], self._q[i, :, 6] = x, self.half[i], 1.0
            for k in range(3):
                changed |= self._set_flag(i, k, False)
            self._touched[i] = True
        self.gone[mask] = False
        self.claw[mask] = START
        self.closed[mask] = False
        self.held[mask] = -1
        self.offset[mask] = 0.0
        self.prev[mask] = 0.0
        self.aim[mask] = np.nan
        self.target[mask] = self.rng.integers(3, size=len(chosen))
        self.template[mask] = self.rng.integers(len(TEMPLATES), size=len(chosen))
        for count in (self.t, self.misses, self.slips, self.drops):
            count[mask] = 0
        self.wrong[mask] = False
        if self.settings.position[1] > 0:
            self._vary_position(chosen)
        if self.group > 1:
            for value in (self._q, self.claw, self.target, self.template):
                value[:] = value[self._leader]
        self._push(changed)
        self._pull()

    def _vary_position(self, chosen: np.ndarray) -> None:
        """Move the claws of the chosen machines toward random points, and stack some named squares."""
        rng, n = self.settings_rng, len(chosen)
        share = rng.uniform(*self.settings.position, (n, 1))
        moved = rng.random(n) >= self.settings.usual_share
        point = rng.uniform(START_LOW, START_HIGH, (n, 2))
        self.claw[chosen] = np.where(moved[:, None], START + share * (point - START), START)
        for i in chosen[moved & (rng.random(n) < self.settings.stacked)]:
            named, other = self.target[i], (self.target[i] + 1) % 3
            self._q[i, named, 0] = self._q[i, other, 0] + rng.uniform(-0.01, 0.01)
            self._q[i, named, 2] = 3 * self.half[i] + 0.002

    def support(self) -> tuple[np.ndarray, np.ndarray]:
        """Lowest z the claw tip can reach at its x, and the index of the square under it, -1 for the floor."""
        free = (np.arange(3)[None] != self.held[:, None]) & ~self.gone
        under = free & (np.abs(self.sq[:, :, 0] - self.claw[:, None, 0]) < self.half[:, None])
        top = np.where(under, self.sq[:, :, 1] + 2 * self.half[:, None], -1.0)
        k, z = top.argmax(1), top.max(1)
        return np.where(z < 0, FLOOR_HEIGHT, z), np.where(z < 0, -1, k)

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        """Camera images (n, 3, IMG, IMG) as uint8, and the instructions (n, L_TEXT) as word ids."""
        img = render(self.sq, self.claw, self.closed, self.half, self.light)
        return img.cpu().numpy(), TEXT_TABLE[self.target, self.template]

    def goal(self) -> np.ndarray:
        """Bottom-center of the named square on every machine, (n, 2)."""
        return self.sq[np.arange(self.n), self.target]

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply one action on every machine, then advance the physics by one control step.

        Args:
            action: (n, 3) of dx, dz and grip. A grip above 0.5 closes the claw.

        Returns:
            reward (n,), 1 where the named square was delivered, and done (n,), True where a square was
            delivered or the step limit was reached.
        """
        d = np.clip(np.asarray(action, np.float32)[:, :2], -MAX_STEP, MAX_STEP) * self.gain[:, None]
        d = ((1 - self.lag[:, None]) * d + self.lag[:, None] * self.prev).astype(np.float32)
        self.prev = d
        d = np.clip(d, -MAX_STEP, MAX_STEP)
        close = action[:, 2] > CLOSED
        self.claw[:, 0] = np.clip(self.claw[:, 0] + d[:, 0], 0.03, 0.97)
        floor, _ = self.support()
        self.claw[:, 1] = np.clip(self.claw[:, 1] + d[:, 1], floor, 0.95)
        holding = self.held >= 0
        changed = self._grasp(close)
        # opening the claw, or a slip, releases the held square
        p_slip = self.slip * (SLIP_BASE + SLIP_GAIN * (self.offset / 0.02) ** 2)
        slipped = holding & close & (self.rng.random(self.n) < p_slip) & (np.abs(d).sum(1) > 0)
        self.slips += slipped
        dropped, delivered = self.held.copy(), np.zeros(self.n, bool)
        for i in np.flatnonzero(holding & (~close | slipped)):
            j = self.held[i]
            if self.claw[i, 0] - self.offset[i] < CHUTE_X:
                delivered[i] = True
                self.gone[i, j] = True
                self._q[i, j, :3] = (-2.0, 0.0, HALF + 0.2 * j)  # parked outside the machine
                changed |= self._set_flag(i, j, True)
            else:
                self.drops[i] += ~slipped[i]
                changed |= self._set_flag(i, j, False)  # falls from where it hangs
            self._touched[i, j] = True
            self.held[i] = -1
        # held squares hang from the prongs
        h = np.flatnonzero(self.held >= 0)
        self._q[h, self.held[h], 0] = self.claw[h, 0] - self.offset[h]
        self._q[h, self.held[h], 1] = 0.0
        self._q[h, self.held[h], 2] = self.claw[h, 1] - self.half[h]
        self._q[h, self.held[h], 3:] = (0.0, 0.0, 0.0, 1.0)
        self._touched[h, self.held[h]] = True
        self._push(changed)
        self._simulate()
        self._pull()
        reward = (delivered & (dropped == self.target)).astype(np.float32)
        self.wrong |= delivered & (dropped != self.target)
        self.closed = close
        self.t += 1
        return reward, delivered | (self.t >= T_MAX)

    def _grasp(self, close: np.ndarray) -> bool:
        """Close open claws on the squares under them, which catches with a probability that falls with the offset.

        Args:
            close: (n,) bool, the claws that close in this step or stay closed.

        Returns:
            True if a square changed between physics and the claw.
        """
        floor, k = self.support()
        g = np.flatnonzero(close & ~self.closed & (k >= 0) & (self.claw[:, 1] - floor < GRASP_HEIGHT))
        off = self.claw[g, 0] - self.sq[g, k[g], 0]
        caught = self.rng.random(len(g)) < np.exp(-((off / CATCH_WIDTH) ** 2))
        changed = False
        for i, j, o in zip(g[caught], k[g[caught]], off[caught], strict=True):
            self.held[i], self.offset[i] = j, o
            changed |= self._set_flag(i, j, True)
            self._touched[i, j] = True
        self.misses[g[~caught]] += 1
        return changed
