"""Camera images of ClawGrab, drawn with torch. Ported unchanged from the PicoVLA-D page."""

import torch

from clawgrab.constants import CHUTE_X, COLOR_RGB, HALF, IMG, SIDE


def claw_parts(sq, claw, closed, snap=True):
    """Rectangles that make up the claw in the camera image: the cable, the palm and the two fingers.

    The claw position is the underside of the palm, which rests on top of a square when the claw grabs
    it, and the fingers reach down beside the square. Open fingers are wider apart than a square. When
    the claw closes on a square, the fingers touch its two sides; when it closes on nothing, they meet.
    Every part is one pixel thick.

    Args:
        sq: (n, 3, 2) tensor of bottom-centers of the squares; x < 0 means the square is gone.
        claw: (n, 2) tensor of claw positions.
        closed: (n,) bool tensor, claw closed.
        snap: move the parts to whole pixels, so that their thickness does not depend on the position.

    Returns:
        a list of four rectangles (left, right, bottom, top), each a tensor of shape (n, 1, 1).
    """
    px = 1.0 / IMG
    touching = (torch.abs(sq[:, :, 0] - claw[:, None, 0]) < HALF) & (torch.abs(sq[:, :, 1] + SIDE - claw[:, None, 1]) < 0.02)
    grip = closed & touching.any(1)                              # closed, with a square under the palm
    if snap:
        sq, claw = to_pixels(sq), to_pixels(claw)
    held = sq[torch.arange(len(sq), device=sq.device), touching.float().argmax(1)]
    x = claw[:, 0]
    middle = torch.where(grip, held[:, 0], x)
    z = torch.where(grip, held[:, 1] + 5 * px, claw[:, 1])       # a square is 5 pixels high
    spread = torch.where(grip, 3.0, torch.where(closed, 1.0, 4.0)) * px      # from the middle to each finger
    low = torch.clamp(z - 4 * px, min=px)                        # the fingers stop at the floor
    left, right, half = middle - spread, middle + spread, 0.5 * px
    parts = [(x - half, x + half, z + px, z + 2.0),
             (torch.minimum(left, x) - half, torch.maximum(right, x) + half, z, z + px),
             (left - half, left + half, low, z + px),
             (right - half, right + half, low, z + px)]
    return [tuple(v[:, None, None] for v in part) for part in parts]


def to_pixels(p):
    """Move positions to the pixel grid: x to the center of its column, z to the nearest edge between rows.

    Args:
        p: tensor (..., 2) of positions (x, z).

    Returns:
        tensor of the same shape, the snapped positions.
    """
    return torch.stack([(torch.floor(p[..., 0] * IMG) + 0.5) / IMG, torch.round(p[..., 1] * IMG) / IMG], -1)


def render_torch(sq, claw, closed, device, colors=COLOR_RGB):
    """Front-view images of environments, drawn from square and claw positions.

    Every shape is moved to whole pixels, so a square always covers 5 x 5 pixels and every part of the
    claw is one pixel thick. The squares are drawn in front of the claw.

    Args:
        sq: (n, 3, 2) bottom-centers of the squares; x < 0 means the square is gone.
        claw: (n, 2) claw positions, the underside of the palm.
        closed: (n,) bool, claw closed.
        device: torch device to draw on.
        colors: RGB colors of the three squares, (3, 3), or (n, 3, 3) for other colors in every environment.

    Returns:
        float32 tensor (n, 3, IMG, IMG) on device, values in [0, 1].
    """
    sq = torch.as_tensor(sq, device=device, dtype=torch.float32)
    claw = torch.as_tensor(claw, device=device, dtype=torch.float32)
    closed = torch.as_tensor(closed, device=device)
    n, px = len(claw), 1.0 / IMG
    c = (torch.arange(IMG, device=device, dtype=torch.float32) + 0.5) / IMG
    gx = c[None, None, :]                     # (1, 1, IMG) columns
    gz = (1 - c)[None, :, None]               # (1, IMG, 1) rows, z up
    img = torch.full((n, 3, IMG, IMG), 0.86, device=device)
    img[:, :, (gz < 0.02).expand(1, IMG, IMG)[0]] = 0.55
    chute = ((gx < CHUTE_X) & (gz < 0.12)).expand(1, IMG, IMG)[0]
    img[:, :, chute] = 0.3
    for left, right, bottom, top in claw_parts(sq, claw, closed):
        m = (gx > left) & (gx < right) & (gz > bottom) & (gz < top)
        img = torch.where(m[:, None], torch.tensor(0.12, device=device), img)
    rgb = torch.as_tensor(colors, device=device, dtype=torch.float32).expand(n, 3, 3)
    grid = to_pixels(sq)
    for k in range(3):
        x = grid[:, k, 0, None, None]; z = grid[:, k, 1, None, None]
        m = (torch.abs(gx - x) < 2.5 * px) & (gz > z) & (gz < z + 5 * px)     # (n, IMG, IMG)
        img = torch.where(m[:, None], rgb[:, k, :, None, None], img)
    return img
