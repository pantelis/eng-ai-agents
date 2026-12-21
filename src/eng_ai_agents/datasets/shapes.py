"""The colored-shapes toy dataset (after Figure 30.4 of Torralba, Isola and Freeman).

Each image is one shape (circle, square or triangle) in one of eight colors, with random
size, position and rotation on a dark background. The representation-learning, CLIP and
VLM pages of the book all use this generator, so their experiments share one dataset.
"""

import numpy as np
from PIL import Image, ImageDraw

COLORS = {'red': (220, 50, 50), 'orange': (240, 150, 30), 'yellow': (235, 220, 40),
          'green': (60, 180, 75), 'cyan': (40, 200, 200), 'blue': (60, 90, 220),
          'purple': (150, 60, 200), 'pink': (240, 110, 180)}
CNAMES = list(COLORS)
SHAPES = ['circle', 'square', 'triangle']


def _one(rng, S=32):
    """Draw one random image.

    Args:
        rng: a numpy Generator that supplies all the randomness.
        S: image side in pixels.

    Returns:
        (image, shape index, color index): image is an (S, S, 3) float32 array in [0, 1];
        the shape index points into SHAPES and the color index into CNAMES.
    """
    ci, si = rng.integers(8), rng.integers(3)
    base = np.array(COLORS[CNAMES[ci]], float)
    col = tuple(int(np.clip(c + rng.normal(0, 12), 0, 255)) for c in base)  # small color jitter
    img = Image.new('RGB', (S, S), (20, 20, 20))
    d = ImageDraw.Draw(img)
    r = rng.integers(int(S * 0.22), int(S * 0.36))  # radius
    cx, cy = rng.integers(r, S - r), rng.integers(r, S - r)  # center
    ang = rng.uniform(0, 360)  # rotation in degrees
    if si == 0:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    else:
        n = 4 if si == 1 else 3
        a0 = np.deg2rad(ang) + (np.pi / 4 if si == 1 else -np.pi / 2)
        pts = [(cx + r * np.cos(a0 + 2 * np.pi * k / n), cy + r * np.sin(a0 + 2 * np.pi * k / n))
               for k in range(n)]
        d.polygon(pts, fill=col)
    return np.asarray(img, np.float32) / 255.0, si, ci


def make_dataset(n, seed, S=32):
    """Generate n images with their labels.

    Args:
        n: number of images.
        seed: seed of the random generator; the same seed gives the same dataset.
        S: image side in pixels.

    Returns:
        (X, ys, yc): X is an (n, S, S, 3) float32 array in [0, 1], ys the shape indices
        into SHAPES and yc the color indices into CNAMES, both integer arrays of length n.
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n, S, S, 3), np.float32)
    ys = np.zeros(n, int)
    yc = np.zeros(n, int)
    for i in range(n):
        X[i], ys[i], yc[i] = _one(rng, S)
    return X, ys, yc


def captions(ys, yc):
    """Turn labels into captions such as "a red circle".

    Args:
        ys: shape indices into SHAPES.
        yc: color indices into CNAMES.

    Returns:
        A list of strings, one caption per image.
    """
    return [f"a {CNAMES[c]} {SHAPES[s]}" for s, c in zip(ys, yc)]
