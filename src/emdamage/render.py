"""Draw atoms as shaded spheres and write movies with ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numba as nb
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Helvetica.ttc"


@nb.njit(cache=True)
def _splat(xy, z, rad, col, glow, W, H, bg):
    """
    Draw spheres into a z-buffer, back to front in any order, with shading and fading with depth.
    """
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
                    f = 0.45 + 0.55 * (z[a] - zmin) / (zmax - zmin)  # fade with depth
                    f = max(f, glow[a])
                    for c in range(3):
                        img[j, i, c] = bg[c] * (1 - f) + f * (col[a, c] * s + sp)
    return img


def spheres(
    pos: NDArray,
    radius: NDArray,
    color: NDArray,
    width: int,
    height: int,
    scale: float,
    center: tuple[float, float, float],
    bg: tuple[float, float, float] = (1, 1, 1),
    glow: NDArray | None = None,
    ss: int = 2,
) -> NDArray:
    """Orthographic image of spheres, seen along -z.

    Parameters
    ----------
    pos : NDArray
        Centers, (N, 3), A.
    radius : NDArray
        Radii, (N,), A.
    color : NDArray
        Colors, (N, 3), from 0 to 1.
    width, height : int
        Size of the image, pixels.
    scale : float
        Pixels per A.
    center : tuple of float
        Position that appears in the middle of the image, A.
    bg : tuple of float, default white
        Background color.
    glow : NDArray, optional
        Smallest brightness of each sphere, (N,), from 0 (fades with depth) to 1 (never fades).
    ss : int, default 2
        Supersampling factor.

    Returns
    -------
    NDArray
        Image, (height, width, 3), uint8.
    """
    if len(pos) == 0:
        return np.full((height, width, 3), [int(255 * c) for c in bg], np.uint8)
    k = scale * ss
    xy = np.empty((len(pos), 2), np.float32)
    xy[:, 0] = (pos[:, 0] - center[0]) * k + width * ss / 2
    xy[:, 1] = -(pos[:, 1] - center[1]) * k + height * ss / 2
    g = np.zeros(len(pos), np.float32) if glow is None else glow.astype(np.float32)
    im = _splat(
        xy,
        (pos[:, 2] * k).astype(np.float32),
        (radius * k).astype(np.float32),
        color.astype(np.float32),
        g,
        width * ss,
        height * ss,
        np.array(bg, np.float32),
    )
    im = im.reshape(height, ss, width, ss, 3).mean((1, 3))
    return (np.clip(im, 0, 1) * 255).astype(np.uint8)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Helvetica on a Mac, and the default font of Pillow on other systems."""
    try:
        return ImageFont.truetype(FONT, size, index=1 if bold else 0)
    except OSError:  # not a Mac
        return ImageFont.load_default(size)


def text(img: NDArray, items: list[tuple]) -> NDArray:
    """Write text onto an image. Each item is (x, y, string, size, color, anchor, bold)."""
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for x, y, s, size, rgb, anchor, bold in items:
        dr.text((x, y), s, font=font(size, bold), fill=tuple(rgb), anchor=anchor)
    return np.array(im)


class Movie:
    """MP4 movie, encoded with H.264 by ffmpeg.

    Parameters
    ----------
    path : str or Path
        File to write.
    width, height : int
        Size of the frames, pixels. Both must be even.
    fps : int, default 30
        Frames per second.
    crf : int, default 17
        Quality of the encoder. Lower is better.
    """

    def __init__(self, path: str | Path, width: int, height: int, fps: int = 30, crf: int = 17):
        self.p = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(crf),
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def add(self, img: NDArray, repeat: int = 1) -> None:
        """Append one image, shown for `repeat` frames."""
        for _ in range(repeat):
            self.p.stdin.write(img.tobytes())

    def close(self) -> None:
        """Finish the file."""
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("ffmpeg failed")
