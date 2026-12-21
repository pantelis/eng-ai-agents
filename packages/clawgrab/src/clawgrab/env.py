"""The ClawGrab environment, ported from the PicoVLA-D page with per-episode randomness.

The physics, the grasp rule and the images are those of the page. Two things changed:
every episode comes from an EpisodeSpec, and every catch and slip draw is a counter-based
uniform keyed by (episode seed, step, kind). So an episode does not depend on the other
episodes in the batch, or on the batch size.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp
import newton

from clawgrab.constants import (CATCH_WIDTH, CHUTE_X, CONTROL_DT, HALF, MAX_STEP, SIDE, SLIP_BASE,
                                SLIP_GAIN, SUBSTEPS, T_MAX, TEXT_TABLE)
from clawgrab.layout import EpisodeSpec
from clawgrab.render import render_torch
from clawgrab.seeds import uniform

wp.config.log_level = wp.LOG_WARNING
wp.config.quiet = True

END_REASONS = ("delivered", "wrong_square", "time_limit")


@dataclass
class StepResult:
    """What one call of ClawGrab.step returns, one entry per episode.

    Attributes:
        reward: float32 (n,), 1 on the step the named square was delivered, else 0.
        terminated: bool (n,), the episode ended by a delivery: the named square or a wrong one.
        truncated: bool (n,), the episode reached the step limit T_MAX without a delivery.
        done: bool (n,), terminated or truncated.
        end_reason: str (n,), "delivered", "wrong_square", "time_limit", or "" while running.

    The flags and end_reason stay set on every later step of an ended episode; reward is
    nonzero only on the step of the delivery.
    """

    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    done: np.ndarray
    end_reason: np.ndarray


class ClawGrab:
    """A batch of claw machine episodes, simulated with Newton as parallel worlds.

    The three squares are rigid boxes (side SIDE) with gravity and contact against the floor and
    each other. The claw is a kinematic point moved by the gantry. A caught box is switched to a
    kinematic body that follows the claw, and on release or slip it becomes dynamic again and
    falls. A box released over the chute is delivered and removed from the machine.

    Each slot of the batch runs one episode, given by its EpisodeSpec. An episode ends on a
    delivery of the named square (reward 1), on a delivery of another square (reward 0), or at
    the step limit. Once it ends, the episode is frozen: later actions for it are ignored and its
    step counter stops.

    Args:
        episodes: the EpisodeSpec of every slot.
        slip: scale of the slip probability.
        catch_width: width of the catch probability exp(-(offset / catch_width)^2).
        as_torch: observe() returns a torch tensor on the device instead of a numpy array.
        device: "cpu" or "cuda"; None picks "cuda" when available, as the page does.
    """

    _draw = staticmethod(uniform)        # test hook: uniform draws keyed by (seed, step, kind)

    def __init__(self, episodes: Sequence[EpisodeSpec], slip: float = 1.0, catch_width: float = CATCH_WIDTH,
                 as_torch: bool = False, device: str | None = None):
        """Build the worlds and start every episode from its spec.

        Args:
            episodes: the EpisodeSpec of every slot, n of them.
            slip: scale of the slip probability.
            catch_width: width of the catch probability.
            as_torch: observe() returns a torch tensor.
            device: "cpu", "cuda" or None for automatic.

        Returns:
            None.
        """
        self.specs = list(episodes)
        n = len(self.specs)
        self.n, self.slip, self.as_torch, self.catch_width = n, slip, as_torch, catch_width
        self.seeds = np.array([s.seed for s in self.specs], dtype=np.uint64)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        world = newton.ModelBuilder()
        box = newton.ModelBuilder.ShapeConfig(density=200.0, mu=0.6)
        for k in range(3):
            b = world.add_body(xform=wp.transform(p=wp.vec3(0.3 + 0.2 * k, 0.0, HALF), q=wp.quat_identity()), label=f"square{k}")
            world.add_shape_box(b, hx=HALF, hy=HALF, hz=HALF, cfg=box)
        builder = newton.ModelBuilder()
        builder.replicate(world, n)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
        self.model = builder.finalize(device=self.device)
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=4)
        self._state, self._next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.collision = newton.CollisionPipeline(self.model, rigid_contact_max=48 * n)
        self.contacts = self.collision.contacts()
        self.flags = np.full(3 * n, int(newton.BodyFlags.DYNAMIC), np.int32)
        self.graph = None
        self.claw = np.zeros((n, 2), np.float32)
        self.closed = np.zeros(n, bool)
        self.held = np.full(n, -1)
        self.gone = np.zeros((n, 3), bool)               # delivered squares, removed from the machine
        self.offset = np.zeros(n, np.float32)
        self.target = np.zeros(n, int)
        self.template = np.zeros(n, int)
        self.t = np.zeros(n, int)
        self.misses = np.zeros(n, int)
        self.slips = np.zeros(n, int)
        self.drops = np.zeros(n, int)
        self.wrong = np.zeros(n, bool)
        self.first_close = np.full(n, -1)
        self.terminated = np.zeros(n, bool)
        self.truncated = np.zeros(n, bool)
        self.end_reason = np.full(n, "", dtype="<U12")
        self.sq = np.zeros((n, 3, 2), np.float32)
        self._q = self._state.body_q.numpy().reshape(n, 3, 7)
        self._touched = np.zeros((n, 3), bool)            # boxes moved by hand this step
        self.reset(np.ones(n, bool))
        self._warm = False

    # -- physics plumbing -------------------------------------------------------------------------
    def _simulate(self):
        """Advance the physics by CONTROL_DT in SUBSTEPS substeps (captured as a CUDA graph on the GPU).

        Args:
            None.

        Returns:
            None.
        """
        dt = CONTROL_DT / SUBSTEPS

        def advance():
            """Run SUBSTEPS solver substeps, swapping the double-buffered states.

            Args:
                None.

            Returns:
                None.
            """
            for _ in range(SUBSTEPS):
                self._state.clear_forces()
                self.collision.collide(self._state, self.contacts)
                self.solver.step(self._state, self._next_state, self.control, self.contacts, dt)
                self._state, self._next_state = self._next_state, self._state

        if self.device != "cuda" or not getattr(self, "_warm", True):
            self._warm = True                               # first call compiles the kernels outside a capture
            return advance()
        if self.graph is None:
            with wp.ScopedCapture() as capture:
                advance()
            self.graph = capture.graph
        wp.capture_launch(self.graph)

    def _push(self, flags_changed):
        """Write the host copy of the box poses to the device; zero the velocity of every box moved by hand.

        Args:
            flags_changed: True when a kinematic or dynamic flag changed and the model must be updated.

        Returns:
            None.
        """
        self._state.body_q.assign(self._q.reshape(-1, 7))
        if self._touched.any():
            qd = self._state.body_qd.numpy().reshape(self.n, 3, 6)
            qd[self._touched] = 0.0
            self._state.body_qd.assign(qd.reshape(-1, 6))
            self._touched[:] = False
        if flags_changed:
            self.model.body_flags.assign(self.flags)
            self.solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)

    def _pull(self):
        """Read the box poses from the device and update sq (bottom-centers).

        Args:
            None.

        Returns:
            None.
        """
        self._q = self._state.body_q.numpy().reshape(self.n, 3, 7)
        self.sq[..., 0] = np.where(self.gone, -1.0, self._q[..., 0])
        self.sq[..., 1] = np.where(self.gone, 0.0, self._q[..., 2] - HALF)

    def _set_flag(self, i, k, kinematic):
        """Mark box k of environment i kinematic or dynamic.

        Args:
            i: environment index.
            k: box index, 0..2.
            kinematic: True for kinematic, False for dynamic.

        Returns:
            True if the flag changed.
        """
        f = int(newton.BodyFlags.KINEMATIC if kinematic else newton.BodyFlags.DYNAMIC)
        j = 3 * i + k
        changed = self.flags[j] != f
        self.flags[j] = f
        return changed

    def _freeze(self, mask):
        """Save the box poses and velocities of ended episodes before the physics advances.

        The worlds do not touch each other, so putting these values back after the step keeps an
        ended episode exactly as it was (a square still falling stays where it was) and leaves the
        other worlds unchanged.

        Args:
            mask: bool array (n,), the ended episodes.

        Returns:
            (mask, poses, velocities) with poses float32 (k, 3, 7) and velocities float32 (k, 3, 6)
            of the k ended episodes, or None when no episode has ended.
        """
        if not mask.any():
            return None
        q = self._state.body_q.numpy().reshape(self.n, 3, 7)[mask].copy()
        qd = self._state.body_qd.numpy().reshape(self.n, 3, 6)[mask].copy()
        return mask.copy(), q, qd

    def _thaw(self, frozen):
        """Put back the box poses and velocities that _freeze saved.

        Args:
            frozen: the return value of _freeze.

        Returns:
            None.
        """
        if frozen is None:
            return
        mask, q, qd = frozen
        all_q = self._state.body_q.numpy().reshape(self.n, 3, 7)
        all_qd = self._state.body_qd.numpy().reshape(self.n, 3, 6)
        all_q[mask], all_qd[mask] = q, qd
        self._state.body_q.assign(all_q.reshape(-1, 7))
        self._state.body_qd.assign(all_qd.reshape(-1, 6))

    # -- ClawGrab API -----------------------------------------------------------------------------
    def reset(self, mask=None):
        """Start the episodes selected by mask again from their specs.

        The scripted expert's aim (the attribute aim, made by expert_action) of the restarted
        slots is cleared, so a restarted episode draws its aims as a fresh one does.

        Args:
            mask: bool array (n,), the slots to restart; None restarts all.

        Returns:
            None.
        """
        mask = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        self._pull()
        changed = False
        for i in np.flatnonzero(mask):
            spec = self.specs[i]
            self._q[i] = 0.0
            self._q[i, :, 0], self._q[i, :, 2], self._q[i, :, 6] = spec.square_x, HALF, 1.0
            for k in range(3):
                changed |= self._set_flag(i, k, False)
            self._touched[i] = True
            self.claw[i] = spec.start
            self.target[i] = spec.target
            self.template[i] = spec.template
        self.gone[mask] = False
        self.closed[mask] = False
        self.held[mask] = -1
        for a in (self.t, self.misses, self.slips, self.drops):
            a[mask] = 0
        self.wrong[mask] = False
        self.first_close[mask] = -1
        self.terminated[mask] = False
        self.truncated[mask] = False
        self.end_reason[mask] = ""
        if hasattr(self, "aim"):                 # the scripted expert's aim belongs to one attempt
            self.aim[mask] = np.nan
        self._push(True)
        self._pull()

    def support(self):
        """Lowest z the claw can reach at its x, and the square under it.

        Args:
            None.

        Returns:
            z: float (n,), the top of the square under the claw, or 0.02 over the floor.
            k: int (n,), index of the square under the claw, -1 for the floor.
        """
        free = (np.arange(3)[None] != self.held[:, None]) & ~self.gone
        under = free & (np.abs(self.sq[:, :, 0] - self.claw[:, None, 0]) < HALF)
        top = np.where(under, self.sq[:, :, 1] + SIDE, -1.0)
        k, z = top.argmax(1), top.max(1)
        return np.where(z < 0, 0.02, z), np.where(z < 0, -1, k)

    def observe(self):
        """Camera image and instruction of every episode.

        Args:
            None.

        Returns:
            images: float32 (n, 3, IMG, IMG), numpy, or a torch tensor on the device when as_torch.
            text: int (n, L_TEXT) word ids of the instructions.
        """
        img = render_torch(self.sq, self.claw, self.closed, self.device)
        if not self.as_torch:
            img = img.cpu().numpy()
        return img, TEXT_TABLE[self.target, self.template]

    def goal(self):
        """Bottom-center of the named square of every episode.

        Args:
            None.

        Returns:
            float32 (n, 2), (x, z); x is -1 once the square is gone.
        """
        return self.sq[np.arange(self.n), self.target]

    def state(self):
        """Low-dimensional state of every episode.

        Args:
            None.

        Returns:
            float32 (n, 10): claw x, claw z, closed, held (-1 for none), then x and z of each of
            the three squares (x = -1, z = 0 for a delivered square).
        """
        return np.concatenate([self.claw, self.closed[:, None], self.held[:, None],
                               self.sq.reshape(self.n, 6)], 1).astype(np.float32)

    @property
    def done(self):
        """Episodes that have ended.

        Args:
            None.

        Returns:
            bool (n,), terminated or truncated.
        """
        return self.terminated | self.truncated

    def step(self, action: np.ndarray) -> StepResult:
        """Apply (dx, dz, grip) on every running episode, then advance the physics by one control step.

        The actions of ended episodes are replaced by a no-op (no move, grip unchanged).

        Args:
            action: float array (n, 3), the moves dx and dz and the grip (closed above 0.5).

        Returns:
            the StepResult of this step.
        """
        active = ~self.done
        action = np.array(action, np.float32, copy=True)
        action[~active, :2] = 0.0
        action[~active, 2] = self.closed[~active]
        d = np.clip(action[:, :2], -MAX_STEP, MAX_STEP)
        close = action[:, 2] > 0.5
        self.claw[:, 0] = np.clip(self.claw[:, 0] + d[:, 0], 0.03, 0.97)
        floor, _ = self.support()
        self.claw[:, 1] = np.clip(self.claw[:, 1] + d[:, 1], floor, 0.95)
        holding = self.held >= 0
        # closing an open claw on a square under it may catch the square
        floor, k = self.support()
        grab = close & ~self.closed & (k >= 0) & (self.claw[:, 1] - floor < 0.02)
        g = np.flatnonzero(grab)
        off = self.claw[g, 0] - self.sq[g, k[g], 0]
        caught = self._draw(self.seeds, self.t, "catch")[g] < np.exp(-(off / self.catch_width) ** 2)
        changed = False
        for i, kk, o in zip(g[caught], k[g[caught]], off[caught]):
            self.held[i], self.offset[i] = kk, o
            changed |= self._set_flag(i, kk, True)
            self._touched[i, kk] = True
        self.misses[g[~caught]] += 1
        # opening, or a slip, releases the held square
        p_slip = self.slip * (SLIP_BASE + SLIP_GAIN * (self.offset / 0.02) ** 2)
        slipped = holding & close & (self._draw(self.seeds, self.t, "slip") < p_slip) & (np.abs(d).sum(1) > 0)
        drop = holding & (~close | slipped)
        self.slips += slipped
        delivered = np.zeros(self.n, bool)
        dropped = self.held.copy()
        for i in np.flatnonzero(drop):
            j = self.held[i]
            if self.claw[i, 0] - self.offset[i] < CHUTE_X:
                delivered[i] = True
                self.gone[i, j] = True
                self._q[i, j, :3] = (-2.0, 0.0, HALF + 0.2 * j)    # parked out of the machine
                changed |= self._set_flag(i, j, True)
            else:
                self.drops[i] += ~slipped[i]
                changed |= self._set_flag(i, j, False)            # falls under gravity from where it hangs
            self._touched[i, j] = True
            self.held[i] = -1
        # held squares move with the claw, between its fingers
        h = np.flatnonzero(self.held >= 0)
        self._q[h, self.held[h], 0] = self.claw[h, 0] - self.offset[h]
        self._q[h, self.held[h], 1] = 0.0
        self._q[h, self.held[h], 2] = self.claw[h, 1] - HALF
        self._q[h, self.held[h], 3:] = (0.0, 0.0, 0.0, 1.0)
        self._touched[h, self.held[h]] = True
        self._push(changed)
        frozen = self._freeze(~active)
        self._simulate()
        self._thaw(frozen)
        self._pull()
        named = delivered & (dropped == self.target) & active
        wrong = delivered & (dropped != self.target) & active
        reward = named.astype(np.float32)
        self.wrong |= wrong
        self.closed = close
        first = active & close & (self.first_close < 0)
        self.first_close[first] = self.t[first]
        self.t += active
        timeout = active & ~delivered & (self.t >= T_MAX)
        self.end_reason[named] = "delivered"
        self.end_reason[wrong] = "wrong_square"
        self.end_reason[timeout] = "time_limit"
        self.terminated |= named | wrong
        self.truncated |= timeout
        return StepResult(reward=reward, terminated=self.terminated.copy(), truncated=self.truncated.copy(),
                          done=self.done.copy(), end_reason=self.end_reason.copy())
