"""Constants of the ClawGrab task, copied from the PicoVLA-D page environment."""

import numpy as np

COLOR_NAMES = ["red", "green", "blue"]
COLOR_RGB = np.array([[0.835, 0.369, 0.0], [0.0, 0.62, 0.451], [0.0, 0.447, 0.698]], dtype=np.float32)
TEMPLATES = ["grab the {} square", "get the {} one", "pick up the {} block"]
VOCAB = ["<pad>"] + sorted({w for t in TEMPLATES for w in t.format("x").split() if w != "x"} | set(COLOR_NAMES))
WORD_ID = {w: i for i, w in enumerate(VOCAB)}
L_TEXT = 5               # instruction length in words, padded
IMG = 64                 # image side in pixels
MAX_STEP = 0.05          # largest claw move per step along each axis
N_BINS = 21              # bins per motion axis; the grip token has 2 values, open and closed
SIDE = 0.08              # side of a square
CHUTE_X = 0.15           # the chute opening spans 0 <= x < CHUTE_X
START = np.array([0.07, 0.9], dtype=np.float32)   # the claw starts above the chute
T_MAX = 60               # step limit of an episode: a clean grab and delivery takes about 48
CATCH_WIDTH = 0.03       # catch probability exp(-(offset / CATCH_WIDTH)^2)
SLIP_BASE, SLIP_GAIN = 0.002, 0.01   # slip probability per carried step: SLIP_BASE + SLIP_GAIN (offset / 0.02)^2

CONTROL_DT = 0.1          # seconds of physics per control step
SUBSTEPS = 16             # physics substeps per control step (even, so the double buffer ends where it started)
HALF = SIDE / 2


def tokenize(color_idx, template_idx):
    """Word ids of one instruction, padded with 0 to L_TEXT words.

    Args:
        color_idx: index into COLOR_NAMES of the target color.
        template_idx: index into TEMPLATES of the sentence form.

    Returns:
        A list of L_TEXT integer word ids; 0 is the pad id.
    """
    words = TEMPLATES[template_idx].format(COLOR_NAMES[color_idx]).split()
    return [WORD_ID[w] for w in words] + [0] * (L_TEXT - len(words))


TEXT_TABLE = np.array([[tokenize(c, t) for t in range(len(TEMPLATES))] for c in range(3)])
