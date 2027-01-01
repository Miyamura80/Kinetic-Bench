"""Procedural, tileable surface textures and rendered text signs.

If `kinetic_bench/assets/textures/<name>.jpg` exists it replaces the procedural
version, so photo-scanned materials can be dropped in without touching scenes.
"""

from __future__ import annotations

import functools
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSET_DIR = Path(__file__).parent / "assets" / "textures"
N = 512


def png(im: Image.Image) -> bytes:
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def _noise(seed: int, octaves=(4, 8, 16, 32, 64, 128), falloff=0.6, aspect=1) -> np.ndarray:
    """Tileable fractal noise in [0, 1]. `aspect` > 1 stretches along x."""
    rng = np.random.default_rng(seed)
    out, amp = np.zeros((N, N)), 1.0
    for o in octaves:
        g = rng.random((o, max(1, o // aspect)))
        g = np.pad(g, ((0, 1), (0, 1)), mode="wrap")
        y = np.linspace(0, g.shape[0] - 1, N, endpoint=False)
        x = np.linspace(0, g.shape[1] - 1, N, endpoint=False)
        yi, xi = y.astype(int), x.astype(int)
        fy, fx = (y - yi)[:, None], (x - xi)[None]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a, b = g[np.ix_(yi, xi)], g[np.ix_(yi, xi + 1)]
        c, d = g[np.ix_(yi + 1, xi)], g[np.ix_(yi + 1, xi + 1)]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        amp *= falloff
    return (out - out.min()) / np.ptp(out)


def _mix(t, a, b) -> np.ndarray:
    return np.asarray(a, float) * (1 - t[..., None]) + np.asarray(b, float) * t[..., None]


def _planks(dark, light, rows, seed):
    img = _mix(_noise(seed, (16, 32, 64, 128, 256), 0.75, aspect=8), dark, light)
    rng, h = np.random.default_rng(seed), N // rows
    for r in range(rows):
        img[r * h : (r + 1) * h] *= rng.uniform(0.85, 1.1)
        img[r * h : (r + 1) * h] = np.roll(img[r * h : (r + 1) * h], rng.integers(N), 1)
        img[r * h : r * h + 2] *= 0.45
        c = rng.integers(N - 2)
        img[r * h : (r + 1) * h, c : c + 2] *= 0.45
    return img


def _bricks(brick, mortar, rows, cols, seed, gap=3, stagger=True):
    rng, n = np.random.default_rng(seed), _noise(seed)
    img = _mix(n, np.multiply(mortar, 0.85), mortar)
    h, w = N // rows, N // cols
    for r in range(rows):
        for c in range(cols):
            xs = (np.arange(gap, w) + c * w + (r % 2) * (w // 2) * stagger) % N
            ys = np.arange(r * h + gap, (r + 1) * h)
            tone = np.asarray(brick) * rng.uniform(0.8, 1.15)
            img[np.ix_(ys, xs)] = tone * (0.8 + 0.4 * n[np.ix_(ys, xs)])[..., None]
    return img


def _speckle(a, b, seed, grain):
    rng = np.random.default_rng(seed)
    return _mix(_noise(seed), a, b) + rng.normal(0, grain, (N, N, 1))


GENERATORS = {
    "oak_floor": lambda: _planks((120, 82, 50), (186, 138, 92), 6, 1),
    "walnut": lambda: _planks((62, 40, 26), (112, 74, 48), 2, 2),
    "pine": lambda: _planks((178, 138, 92), (222, 186, 138), 3, 3),
    "brick": lambda: _bricks((158, 78, 60), (188, 180, 168), 8, 4, 4),
    "sandstone": lambda: _bricks((196, 176, 142), (168, 154, 130), 6, 3, 5),
    "tile": lambda: _bricks((226, 228, 226), (170, 170, 168), 4, 4, 6, 4, False),
    "paving": lambda: _bricks((160, 157, 150), (112, 110, 104), 4, 4, 7, 4, False),
    "asphalt": lambda: _speckle((58, 58, 60), (82, 82, 84), 8, 13),
    "concrete": lambda: _speckle((146, 144, 138), (180, 178, 172), 9, 5),
    "plaster": lambda: _speckle((226, 221, 210), (238, 234, 225), 10, 2),
    "grass": lambda: _speckle((58, 82, 34), (112, 132, 62), 11, 16),
    "gravel": lambda: _speckle((112, 108, 100), (172, 166, 156), 12, 24),
    "fabric": lambda: _speckle((88, 100, 114), (108, 120, 134), 13, 9),
    "rug": lambda: _speckle((132, 52, 44), (160, 76, 60), 14, 12),
    "marble": lambda: _mix(_noise(15, (4, 8, 16, 32), 0.7) ** 2.5, (232, 230, 226), (140, 140, 146)),
}


@functools.lru_cache(maxsize=None)
def surface(name: str) -> bytes:
    path = ASSET_DIR / f"{name}.jpg"
    if path.exists():
        return png(Image.open(path).convert("RGB"))
    return png(Image.fromarray(np.clip(GENERATORS[name](), 0, 255).astype(np.uint8)))


def text_sign(text: str, size=(512, 256), bg="white", fg="black", border=True) -> bytes:
    """Text auto-fitted to the sign. Newlines are respected."""
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    pt = size[1]
    while pt > 8:
        f = ImageFont.load_default(pt)
        box = d.multiline_textbbox((0, 0), text, font=f, align="center", spacing=pt // 5)
        if box[2] - box[0] < size[0] * 0.86 and box[3] - box[1] < size[1] * 0.8:
            break
        pt -= 4
    xy = ((size[0] - box[2] - box[0]) / 2, (size[1] - box[3] - box[1]) / 2)
    d.multiline_text(xy, text, font=f, fill=fg, align="center", spacing=pt // 5)
    if border:
        d.rectangle([4, 4, size[0] - 5, size[1] - 5], outline=fg, width=5)
    return png(im)


def gauge(value: float, lo=0, hi=150, label="OIL TEMP  °C") -> bytes:
    """Analog dial; the needle sweeps 270 degrees clockwise from lower left."""
    s = 768
    im = Image.new("RGB", (s, s), (40, 42, 46))
    d, c = ImageDraw.Draw(im), s / 2
    d.ellipse([14, 14, s - 14, s - 14], fill="white", outline=(20, 20, 20), width=12)

    def pt(v, r):
        a = np.radians(225 - 270 * (v - lo) / (hi - lo))
        return c + r * np.cos(a), c - r * np.sin(a)

    d.arc([60, 60, s - 60, s - 60], 135 + 270 * (100 - lo) / (hi - lo), 405, fill=(205, 40, 30), width=22)
    for v in range(lo, hi + 1, 5):
        major = v % 25 == 0
        d.line([pt(v, 322), pt(v, 270 if major else 296)], fill="black", width=9 if major else 4)
        if major:
            d.text(pt(v, 222), str(v), font=ImageFont.load_default(54), fill="black", anchor="mm")
    d.text((c, c + 190), label, font=ImageFont.load_default(34), fill="black", anchor="mm")
    d.line([pt(value, -50), pt(value, 288)], fill=(190, 20, 20), width=13)
    d.ellipse([c - 24, c - 24, c + 24, c + 24], fill="black")
    return png(im)


def solar_cells(defect: str | None = None, seed=0) -> bytes:
    """PV module. defect: None, 'cracked' (shattered glass) or 'droppings' (harmless)."""
    w, h = 384, 640
    im = Image.new("RGB", (w, h), (18, 30, 62))
    d, rng = ImageDraw.Draw(im), np.random.default_rng(seed)
    for x in range(0, w + 1, w // 6):
        d.line([(x, 0), (x, h)], fill=(150, 160, 178), width=3)
    for y in range(0, h + 1, h // 10):
        d.line([(0, y), (w, y)], fill=(150, 160, 178), width=3)
    if defect == "cracked":
        cx, cy = w * 0.5, h * 0.45
        d.ellipse([cx - 62, cy - 62, cx + 62, cy + 62], fill=(8, 8, 8))
        for a in np.linspace(0, 2 * np.pi, 22, endpoint=False):
            p, ang = [(cx, cy)], a
            for r in (70, 130, 200, 290):
                ang += rng.normal(0, 0.12)
                p.append((cx + r * np.cos(ang), cy + r * np.sin(ang)))
            d.line(p, fill=(238, 242, 248), width=5)
    elif defect == "droppings":
        for _ in range(5):
            x, y, r = rng.uniform(60, w - 60), rng.uniform(60, h - 60), rng.uniform(12, 24)
            d.ellipse([x - r, y - r, x + r, y + r * 1.5], fill=(232, 230, 215))
    d.rectangle([0, 0, w - 1, h - 1], outline=(196, 200, 205), width=9)
    return png(im)


def gradient_sky(top, horizon, size=256) -> bytes:
    """Equirect-free sky: a vertical gradient used for every cube side."""
    t = np.linspace(0, 1, size)[:, None].repeat(size, 1)
    return png(Image.fromarray(_mix(t, top, horizon).astype(np.uint8)))
