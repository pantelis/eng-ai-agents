"""A sharp drawing of ClawGrab for a person who watches an episode. Policies never see it.

The camera image (render.py) is 64 x 64 pixels. When the claw grips a square, that image centers the
fingers on the square and the cable on the claw, so after an off-center catch the cable looks attached
beside the middle. The published datasets and policies depend on that image, so it stays as it is.
Here the cable is always midway between the fingers, and closed fingers fit tightly around the square
they hold. For that, a held square is drawn in the middle of the claw, up to half its width from where
the simulator has it. The simulated claw is a point without fingers, so neither picture is exact.
"""

import numpy as np

from clawgrab.constants import CHUTE_X, COLOR_RGB, HALF, IMG, SIDE


SIZE = 512               # side of the drawing in pixels
CHUTE_TOP, FLOOR_TOP = 0.12, 0.02
BAR = 1 / IMG            # thickness of the cable, the palm and the fingers
FINGER = 4 * BAR         # how far the fingers reach below the palm
OPEN, SHUT = 4 * BAR, BAR    # from the cable to each finger, with no square between them


def _bar(center, bottom, top):
    """An upright bar.

    Args:
        center: x of its middle.
        bottom: z of its lower end.
        top: z of its upper end.

    Returns:
        (left, right, bottom, top).
    """
    return center - BAR / 2, center + BAR / 2, bottom, top


def claw_parts(state):
    """Rectangles that make up the claw in the drawing: the cable, the palm and the two fingers.

    Args:
        state: the 10 state values of an episode (ClawGrab.state).

    Returns:
        a list of four rectangles (left, right, bottom, top).
    """
    x, z, closed, held = (float(v) for v in state[:4])
    spread = OPEN
    if closed > 0.5:  # held is the index of the square in the claw, -1 for none
        spread = HALF + BAR / 2 if held >= 0 else SHUT
    low = max(z - FINGER, BAR)
    return [_bar(x, z + BAR, 1.0), (x - spread - BAR / 2, x + spread + BAR / 2, z, z + BAR),
            _bar(x - spread, low, z + BAR), _bar(x + spread, low, z + BAR)]


def draw(state, size=SIZE):
    """The machine as an image, drawn from the state values.

    Args:
        state: the 10 state values of an episode (ClawGrab.state).
        size: side of the image in pixels.

    Returns:
        uint8 array (size, size, 3).
    """
    image = np.full((size, size, 3), 0.86, np.float32)
    edges = np.arange(size, dtype=np.float32)

    def cover(low, high):
        """How much of each pixel lies between low and high, which keeps slow moves smooth."""
        return np.clip(np.minimum(high * size, edges + 1) - np.maximum(low * size, edges), 0, 1)

    def fill(left, right, bottom, top, color):
        """Paint a rectangle over the image."""
        columns, rows = cover(left, right), cover(1 - top, 1 - bottom)
        c, r = np.flatnonzero(columns), np.flatnonzero(rows)
        if not len(c) or not len(r):
            return
        part = np.s_[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
        alpha = np.outer(rows[part[0]], columns[part[1]])[..., None]
        image[part] += alpha * (np.asarray(color, np.float32) - image[part])

    fill(0, 1, 0, FLOOR_TOP, (0.55,) * 3)
    fill(0, CHUTE_X, 0, CHUTE_TOP, (0.3,) * 3)
    for rectangle in claw_parts(state):
        fill(*rectangle, (0.12,) * 3)
    for k, color in enumerate(COLOR_RGB):
        x, z = float(state[4 + 2 * k]), float(state[5 + 2 * k])
        if x >= 0:  # a delivered square has x = -1
            if k == state[3]:
                x = float(state[0])
            fill(x - HALF, x + HALF, z, z + SIDE, color)
    return np.rint(image * 255).astype(np.uint8)
