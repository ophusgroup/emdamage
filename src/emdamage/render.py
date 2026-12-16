"""Draw atoms as shaded spheres (numba, orthographic, z-buffer) and write MP4 movies with ffmpeg."""
from __future__ import annotations

import subprocess

import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Helvetica.ttc"


@nb.njit(cache=True)
def _splat(xy, z, rad, col, glow, W, H, bg):
    img = np.empty((H, W, 3), np.float32)
    zb = np.full((H, W), -1e9, np.float32)
    img[:] = bg
    zmin, zmax = z.min(), z.max() + 1e-6
    for a in range(len(z)):
        x0, y0, r = xy[a, 0], xy[a, 1], rad[a]
        for j in range(max(0, int(y0 - r)), min(H, int(y0 + r) + 2)):
            for i in range(max(0, int(x0 - r)), min(W, int(x0 + r) + 2)):
                dx, dy = i - x0, j - y0
                q = r * r - dx * dx - dy * dy
                if q <= 0:
                    continue
                h = np.sqrt(q)
                zz = z[a] + h
                if zz > zb[j, i]:
                    zb[j, i] = zz
                    nx, ny, nz = dx / r, dy / r, h / r
                    li = max(0.0, -0.45 * nx - 0.55 * ny + 0.70 * nz)
                    s = 0.42 + 0.62 * li
                    sp = 0.30 * max(0.0, -0.30 * nx - 0.36 * ny + 0.88 * nz) ** 24
                    f = 0.45 + 0.55 * (z[a] - zmin) / (zmax - zmin)          # fade with depth
                    f = max(f, glow[a])
                    for c in range(3):
                        img[j, i, c] = bg[c] * (1 - f) + f * (col[a, c] * s + sp)
    return img


def spheres(pos, radius, color, width, height, scale, center, bg=(1, 1, 1), glow=None, ss=2):
    """pos (N, 3) in A, viewed along -z. scale in pixels per A. Returns an (H, W, 3) uint8 image."""
    if len(pos) == 0:
        return np.full((height, width, 3), [int(255 * c) for c in bg], np.uint8)
    k = scale * ss
    xy = np.empty((len(pos), 2), np.float32)
    xy[:, 0] = (pos[:, 0] - center[0]) * k + width * ss / 2
    xy[:, 1] = -(pos[:, 1] - center[1]) * k + height * ss / 2
    g = np.zeros(len(pos), np.float32) if glow is None else glow.astype(np.float32)
    im = _splat(xy, (pos[:, 2] * k).astype(np.float32), (radius * k).astype(np.float32), color.astype(np.float32), g,
                width * ss, height * ss, np.array(bg, np.float32))
    im = im.reshape(height, ss, width, ss, 3).mean((1, 3))
    return (np.clip(im, 0, 1) * 255).astype(np.uint8)


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT, size, index=1 if bold else 0)
    except OSError:                                  # not a Mac
        return ImageFont.load_default(size)


def text(img, items):
    """items: (x, y, string, size, rgb, anchor, bold)."""
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for x, y, s, size, rgb, anchor, bold in items:
        dr.text((x, y), s, font=font(size, bold), fill=tuple(rgb), anchor=anchor)
    return np.array(im)


class Movie:
    def __init__(self, path, width, height, fps=30, crf=17):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                   "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", str(path)],
                                  stdin=subprocess.PIPE)

    def add(self, img, repeat=1):
        for _ in range(repeat):
            self.p.stdin.write(img.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("ffmpeg failed")
