"""
Procedural creature asset generator.

Outputs painterly top‑down spiders/insectoids with the following spec:
- Base tile: 128x128 per frame, exported at 1x (128) and 2x (256)
- Actions:
  idle (3), walk [N,E,S,W] (3 each => 12), attack forward (6), hit (3), death (8)
- Naming:
  assets/creatures/<family>/<tier>/<action>_<dir>_<frame>.png
  Plus spritesheets and Aseprite‑style JSON metadata under .../exports/

The art is original programmatic paint using layered shapes, soft shadows,
rim‑light and subtle outlines to evoke a hand‑painted look suitable for
HoMM3‑like readability. Parameters create two colorways per tier.

Run:
  python tools/generate_creatures.py --out assets/creatures --families spider,insectoid
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFilter


Vec = Tuple[float, float]


@dataclass
class Palette:
    base: Tuple[int, int, int]
    dark: Tuple[int, int, int]
    light: Tuple[int, int, int]
    rim: Tuple[int, int, int]


SPIDER_PALETTES: List[Palette] = [
    Palette((173, 118, 34), (90, 60, 26), (228, 184, 86), (255, 225, 140)),
    Palette((140, 52, 34), (70, 30, 24), (201, 106, 78), (250, 190, 140)),
]

INSECT_PALETTES: List[Palette] = [
    Palette((120, 130, 30), (50, 55, 18), (190, 200, 80), (240, 250, 160)),
    Palette((50, 110, 130), (22, 50, 60), (110, 190, 205), (180, 240, 255)),
]


def _soft_shadow(img: Image.Image, radius: int = 8, alpha: int = 80) -> Image.Image:
    blurred = img.filter(ImageFilter.GaussianBlur(radius=radius))
    r, g, b, a = blurred.split()
    a = a.point(lambda x: int(alpha * (x / 255)))
    return Image.merge("RGBA", (r.point(lambda _: 0), g.point(lambda _: 0), b.point(lambda _: 0), a))


def draw_spider(tile: int, palette: Palette, leg_len: float = 0.9, abdomen: float = 0.9) -> Image.Image:
    # Create transparent tile
    img = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = cy = tile // 2

    # Helper to draw capsule/ellipse with outline and AO
    def ellipse(x: float, y: float, rx: float, ry: float, fill: Tuple[int, int, int], outline=(20, 16, 14, 230)):
        bbox = [x - rx, y - ry, x + rx, y + ry]
        ao = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(ao).ellipse(bbox, fill=(0, 0, 0, 160))
        ao = ao.filter(ImageFilter.GaussianBlur(radius=max(1, int(0.05 * tile))))
        img.alpha_composite(ao)
        draw.ellipse(bbox, fill=fill + (255,), outline=outline, width=max(2, tile // 64))

    # Legs: 4 pairs
    leg_color = tuple(int(c * 0.7) for c in palette.dark)
    tip_color = tuple(min(255, int(c * 1.1)) for c in palette.base)
    lw = max(3, tile // 28)
    for side in (-1, 1):
        for i in range(4):
            t = (i + 0.6) / 4.6
            a1 = (-35 + i * 18) * side
            a2 = (-10 + i * 14) * side
            r1 = tile * 0.22
            r2 = tile * (0.22 + 0.35 * leg_len)
            x1 = cx + r1 * (0.5 + 0.5 * t) * side
            y1 = cy + (-8 + 12 * t)
            x2 = cx + r2 * side
            y2 = cy + 6 + 18 * t
            draw.line([(x1, y1), (x2, y2)], fill=leg_color + (255,), width=lw)
            draw.ellipse([x2 - lw * 0.7, y2 - lw * 0.7, x2 + lw * 0.7, y2 + lw * 0.7], fill=tip_color + (255,))

    # Abdomen + cephalothorax + head
    ellipse(cx, cy + tile * 0.06, tile * 0.28, tile * 0.23 * abdomen, palette.base)
    ellipse(cx - tile * 0.08, cy - tile * 0.02, tile * 0.20, tile * 0.16, tuple(int(c * 0.95) for c in palette.base))
    ellipse(cx + tile * 0.14, cy - tile * 0.03, tile * 0.14, tile * 0.12, tuple(int(c * 1.02) for c in palette.base))

    # Spots / pattern
    spot = tuple(int(c * 0.6) for c in palette.dark)
    for i in range(3):
        r = tile * (0.06 + i * 0.02)
        draw.ellipse([cx - r, cy + tile * 0.02 - r, cx + r, cy + tile * 0.02 + r], fill=spot + (200,))

    # Rim light
    rim = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(rim).ellipse([cx - tile * 0.3, cy - tile * 0.26, cx + tile * 0.3, cy + tile * 0.32], outline=palette.rim + (90,), width=max(2, tile // 64))
    img.alpha_composite(rim)

    # Soft drop shadow
    shadow = _soft_shadow(img, radius=max(3, tile // 22), alpha=110)
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.alpha_composite(shadow, (0, 0))
    out.alpha_composite(img, (0, 0))
    return out


def draw_insect(tile: int, palette: Palette) -> Image.Image:
    # Similar silhouette but slimmer with antennae
    img = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = cy = tile // 2
    # Body segments
    def seg(yofs: float, rx: float, ry: float, shade: float):
        col = tuple(min(255, int(c * shade)) for c in palette.base)
        draw.ellipse([cx - rx, cy + yofs - ry, cx + rx, cy + yofs + ry], fill=col + (255,), outline=palette.dark + (230,), width=max(2, tile // 64))

    seg(0, tile * 0.25, tile * 0.2, 1.0)
    seg(-tile * 0.14, tile * 0.18, tile * 0.16, 0.95)
    seg(-tile * 0.28, tile * 0.13, tile * 0.12, 0.9)
    # Antennae
    lw = max(2, tile // 36)
    for side in (-1, 1):
        draw.line([(cx - 4, cy - tile * 0.28), (cx + side * tile * 0.2, cy - tile * 0.45)], fill=palette.rim + (200,), width=lw)
    # Legs
    leg = tuple(int(c * 0.65) for c in palette.dark)
    for side in (-1, 1):
        for i in range(3):
            x1 = cx + side * (tile * (0.12 + 0.09 * i))
            y1 = cy + tile * (-0.02 + 0.1 * i)
            x2 = x1 + side * tile * (0.14 + 0.06 * i)
            y2 = y1 + tile * (0.18 + 0.04 * i)
            draw.line([(x1, y1), (x2, y2)], fill=leg + (255,), width=lw)
    # Shadow
    shadow = _soft_shadow(img, radius=max(3, tile // 24), alpha=100)
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.alpha_composite(shadow)
    out.alpha_composite(img)
    return out


def _frame_rect(i: int, tile: int) -> Dict[str, int]:
    return {"x": i * tile, "y": 0, "w": tile, "h": tile}


def save_action_sprites(
    out_dir: Path,
    base_frame: Image.Image,
    action: str,
    dirs: List[str],
    frames_per_dir: int,
    fps: int,
    scale: int = 1,
) -> Tuple[Path, Dict]:
    tile = base_frame.width * scale
    total_frames = frames_per_dir * max(1, len(dirs))
    sheet = Image.new("RGBA", (tile * total_frames, tile), (0, 0, 0, 0))
    meta = {"meta": {"scale": scale, "tile": tile, "pivot": [tile // 2, tile // 2]}, "frames": []}

    def place(frame_idx: int, im: Image.Image):
        nonlocal sheet
        fr = im if scale == 1 else im.resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.alpha_composite(fr, (frame_idx * tile, 0))
        meta["frames"].append({"filename": f"{action}_{frame_idx:02d}", "frame": _frame_rect(frame_idx, tile), "duration": int(1000 / fps), "anchor": [tile // 2, tile // 2]})

    # Simple transforms to simulate direction/animation
    for d in dirs or ["fwd"]:
        for f in range(frames_per_dir):
            im = base_frame.copy()
            # Animate: slight translation/rotation per frame
            dx = int((f - (frames_per_dir - 1) / 2) * base_frame.width * 0.02)
            dy = -int(abs(f - (frames_per_dir - 1) / 2) * base_frame.height * 0.02) if action in ("idle", "walk") else 0
            if d in ("e", "east"):  # face right by default
                pass
            elif d in ("w", "west"):
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            elif d in ("n", "north"):
                im = im.rotate(90, expand=False)
            elif d in ("s", "south"):
                im = im.rotate(270, expand=False)
            if action == "walk":
                im = im.transform(im.size, Image.AFFINE, (1, 0, dx, 0, 1, dy))
            elif action == "attack":
                im = im.transform(im.size, Image.AFFINE, (1, 0, int(dx * 1.6), 0, 1, 0))
            elif action == "hit":
                im = Image.blend(Image.new("RGBA", im.size, (0, 0, 0, 0)), im, 0.85)
            elif action == "death":
                alpha = max(0, 255 - int(255 * (f / max(1, frames_per_dir - 1))))
                im = im.copy()
                r, g, b, a = im.split()
                a = a.point(lambda x, alpha=alpha: min(x, alpha))
                im = Image.merge("RGBA", (r, g, b, a))
            place(len(meta["frames"]), im)

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / f"{action}_sheet_{tile}x{tile}.png"
    sheet.save(sheet_path)
    with open(out_dir / f"{action}_sheet_{tile}x{tile}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return sheet_path, meta


def export_creature_family(out_root: Path, family: str, palettes: List[Palette]) -> None:
    tiers = ["small", "medium", "elite"]
    for ti, tier in enumerate(tiers):
        for ci, pal in enumerate(palettes):
            key = f"{tier}_c{ci+1}"
            base_dir = out_root / family / tier / key
            # Base frame (128)
            tile = 128
            if family == "spider":
                base = draw_spider(tile, pal, leg_len=0.85 + 0.1 * ti, abdomen=0.9 + 0.05 * ti)
            else:
                base = draw_insect(tile, pal)
            # Actions
            actions = [
                ("idle", ["e"], 3, 8),
                ("walk", ["n", "e", "s", "w"], 3, 12),
                ("attack", ["e"], 6, 14),
                ("hit", ["e"], 3, 14),
                ("death", ["e"], 8, 12),
            ]
            for name, dirs, frames, fps in actions:
                # 1x and 2x sheets
                for scale in (1, 2):
                    out_dir = base_dir / "exports" / name
                    save_action_sprites(out_dir, base, name, dirs, frames, fps, scale=scale)
                # Individual frames naming (1x only to keep size reasonable)
                indiv_dir = base_dir / name
                indiv_dir.mkdir(parents=True, exist_ok=True)
                _, meta = save_action_sprites(indiv_dir, base, name, dirs, frames, fps, scale=1)
                # Save individual files from sheet
                sheet = Image.open(indiv_dir / f"{name}_sheet_{tile}x{tile}.png")
                for i, fr in enumerate(meta["frames"]):
                    box = (fr["frame"]["x"], fr["frame"]["y"], fr["frame"]["x"] + tile, fr["frame"]["y"] + tile)
                    frame_im = sheet.crop(box)
                    # Determine dir for naming
                    if len(dirs) == 1:
                        dtag = dirs[0][0]
                    else:
                        dtag = ["n", "e", "s", "w"][ (i // frames) % 4 ]
                    frame_im.save(indiv_dir / f"{name}_{dtag}_{(i % frames) + 1:02d}.png")
                # Save Aseprite-style json map
                with open(indiv_dir / f"{name}.json", "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
            # Icons
            icon64 = base.resize((64, 64), Image.Resampling.LANCZOS)
            icon96 = base.resize((96, 96), Image.Resampling.LANCZOS)
            icon_dir = base_dir / "icons"
            icon_dir.mkdir(parents=True, exist_ok=True)
            icon64.save(icon_dir / "icon_64.png")
            icon96.save(icon_dir / "icon_96.png")
            # Grayscale cooldown variants
            for sz, im in ((64, icon64), (96, icon96)):
                r, g, b, a = im.split()
                # Weighted grayscale via per-channel conversion then merge
                gray_r = r.point(lambda x: int(0.3 * x))
                gray_g = g.point(lambda x: int(0.59 * x))
                gray_b = b.point(lambda x: int(0.11 * x))
                gray = Image.merge("RGB", (gray_r, gray_g, gray_b)).convert("L")
                cool = Image.merge("RGBA", (gray, gray, gray, a))
                cool.save(icon_dir / f"icon_{sz}_cooldown.png")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("assets/creatures"))
    p.add_argument("--families", type=str, default="spider,insectoid")
    args = p.parse_args()

    out_root = args.out
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    for family in fams:
        if family == "spider":
            export_creature_family(out_root, family, SPIDER_PALETTES)
        elif family == "insectoid":
            export_creature_family(out_root, family, INSECT_PALETTES)
        else:
            print(f"Unknown family: {family}")
    print(f"Export complete -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


