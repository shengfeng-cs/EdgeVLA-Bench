"""Side-by-side & multi-panel comparison GIF and keyframe filmstrip generator for EdgeVLA-Bench.

Composes existing MuJoCo rollout GIFs into synchronized presentation-ready visual comparisons
with crisp dark-header annotations, status badges, and metric subtitles (no extra simulation needed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageSequence


@dataclass
class ComparisonPanel:
    gif_path: Path
    title: str
    subtitle: str
    badge: str  # e.g. "SUCCESS" | "FAIL" | "100% SR"
    badge_ok: bool = True


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_gif_frames(gif_path: Path, target_size: Tuple[int, int]) -> List[Image.Image]:
    frames: List[Image.Image] = []
    with Image.open(gif_path) as im:
        for fr in ImageSequence.Iterator(im):
            rgb = fr.convert("RGB")
            if rgb.size != target_size:
                rgb = rgb.resize(target_size, Image.Resampling.BILINEAR)
            frames.append(rgb)
    return frames


def compose_side_by_side_gif(
    panels: List[ComparisonPanel],
    output_gif: Path,
    banner_title: str,
    panel_size: Tuple[int, int] = (320, 240),
    duration_ms: int = 90,
    max_frames: int = 70,
    save_filmstrip_png: Optional[Path] = None,
) -> Path:
    """Compose 2-4 rollout GIFs into one synchronized side-by-side animated GIF (+ optional PNG strip)."""
    if not panels:
        raise ValueError("At least one ComparisonPanel is required.")

    loaded: List[List[Image.Image]] = []
    for p in panels:
        if not p.gif_path.is_file():
            raise FileNotFoundError(f"Rollout GIF not found: {p.gif_path}")
        loaded.append(_load_gif_frames(p.gif_path, panel_size))

    # Synchronize length by holding each completed rollout on its final frame until longest finishes
    n_raw = max(len(fr) for fr in loaded)
    stride = max(1, (n_raw + max_frames - 1) // max_frames)
    frame_indices = list(range(0, n_raw, stride))
    if frame_indices[-1] != n_raw - 1:
        frame_indices.append(n_raw - 1)

    pw, ph = panel_size
    gap = 10
    pad = 12
    top_banner_h = 44
    panel_header_h = 54
    total_w = pad * 2 + len(panels) * pw + (len(panels) - 1) * gap
    total_h = top_banner_h + panel_header_h + ph + pad

    font_banner = _load_font(17)
    font_title = _load_font(14)
    font_sub = _load_font(11)
    font_badge = _load_font(11)

    composed_frames: List[Image.Image] = []
    for step_idx, raw_i in enumerate(frame_indices):
        canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)

        # Top banner
        draw.rectangle([0, 0, total_w, top_banner_h], fill=(30, 58, 138))
        draw.text((pad, 11), banner_title, fill=(255, 255, 255), font=font_banner)
        prog_txt = f"Frame {step_idx + 1}/{len(frame_indices)}"
        draw.text((total_w - 110, 14), prog_txt, fill=(191, 219, 254), font=font_sub)

        for idx, (panel, frames) in enumerate(zip(panels, loaded)):
            x0 = pad + idx * (pw + gap)
            y_hdr = top_banner_h + 4
            y_img = top_banner_h + panel_header_h

            # Panel header box
            draw.rectangle([x0, y_hdr, x0 + pw, y_img - 2], fill=(30, 41, 59))
            draw.text((x0 + 8, y_hdr + 6), panel.title, fill=(248, 250, 252), font=font_title)
            draw.text((x0 + 8, y_hdr + 28), panel.subtitle, fill=(148, 163, 184), font=font_sub)

            # Status pill badge at top-right of panel header
            badge_bg = (22, 163, 74) if panel.badge_ok else (220, 38, 38)
            bx1 = x0 + pw - 6
            badge_w = max(58, int(draw.textlength(panel.badge, font=font_badge)) + 16)
            bx0 = max(x0 + pw - 140, bx1 - badge_w)
            draw.rounded_rectangle([bx0, y_hdr + 6, bx1, y_hdr + 24], radius=7, fill=badge_bg)
            draw.text((bx0 + 8, y_hdr + 8), panel.badge, fill=(255, 255, 255), font=font_badge)

            # Paste synchronized frame (freeze on last frame when rollout ended early)
            fr = frames[min(raw_i, len(frames) - 1)]
            canvas.paste(fr, (x0, y_img))

            # Subtle border colored by outcome once rollout reaches its final frame
            if raw_i >= len(frames) - 1:
                border_col = (34, 197, 94) if panel.badge_ok else (239, 68, 68)
                draw.rectangle([x0, y_img, x0 + pw - 1, y_img + ph - 1], outline=border_col, width=2)

        composed_frames.append(canvas)

    output_gif.parent.mkdir(parents=True, exist_ok=True)
    # Quantize frames with adaptive palette for crisp colors & compact size
    pal_frames = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in composed_frames]
    pal_frames[0].save(
        output_gif,
        save_all=True,
        append_images=pal_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )

    # Optionally save a static 4-keyframe storyboard PNG for PDF/PPT/whitepaper embedding
    if save_filmstrip_png is not None and composed_frames:
        n_c = len(composed_frames)
        picks = sorted({0, n_c // 3, (2 * n_c) // 3, n_c - 1})
        strip_h = len(picks) * total_h + (len(picks) - 1) * 8
        strip = Image.new("RGB", (total_w, strip_h), (241, 245, 249))
        for k, fi in enumerate(picks):
            strip.paste(composed_frames[fi], (0, k * (total_h + 8)))
        save_filmstrip_png.parent.mkdir(parents=True, exist_ok=True)
        strip.save(save_filmstrip_png)

    return output_gif
