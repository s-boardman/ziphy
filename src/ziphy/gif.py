"""Streaming palette quantization and animated GIF encoding via Pillow."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from PIL import Image


def figure_to_quantized_frame(
    fig: Figure,
    colors: int = 256,
    palette: Image.Image | None = None,
) -> Image.Image:
    """Render a Matplotlib Figure canvas to a palette-quantized PIL Image.

    Pass the first frame as ``palette`` for every later frame so that the same data value
    maps to the same GIF colour throughout the animation. This relies on frame 0 already
    containing the whole colour range (the colourbar does), so later frames add no new colours.
    """
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = Image.fromarray(rgba, mode="RGBA").convert("RGB")
    if palette is None:
        palette = rgb.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    # Map every frame (including the one the palette came from) by nearest palette colour,
    # so identical pixels get identical indices in every frame.
    return rgb.quantize(palette=palette, dither=Image.Dither.NONE)


def save_gif(
    frames: Iterable[Image.Image],
    output: str | Path,
    fps: float = 4.0,
    duration_ms: int | None = None,
    loop: int = 0,
    optimize: bool = True,
) -> Path:
    """Save quantized PIL Image frames as an animated GIF."""
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("Cannot write GIF with zero frames.")

    if duration_ms is None:
        if fps <= 0:
            raise ValueError("fps must be > 0.")
        duration_ms = max(20, int(round(1000.0 / fps)))

    out_path = Path(output).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    first, *rest = frame_list
    first.save(
        out_path,
        format="GIF",
        save_all=True,
        append_images=rest,
        duration=duration_ms,
        loop=loop,
        optimize=optimize,
        disposal=2,
    )
    return out_path
