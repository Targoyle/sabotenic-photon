#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 800, 500
LEFT, RIGHT, TOP, BOTTOM = 70, 776, 16, 440
XMIN, XMAX, YMIN, YMAX = -16384, 540672, 0, 120
XTICKS = [0, 131072, 262144, 393216, 524288]
YTICKS = [0, 20, 40, 60, 80, 100, 120]
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, SOFT, GRID, FRAME, EDGE = "#1a1a1a", "#444444", "#e6e6e6", "#333333", "#cccccc"
SERIES = [
    ("llama-cpp-upstream", "llama.cpp (upstream)", "#1baf7a", "circle", 1),
    ("llama-cpp-unsloth", "llama.cpp (Unsloth fork)", "#2a78d6", "square", 0),
    ("sabotenic-photon", "Sabotenic-PHOTON", "#eb6834", "triangle", 2),
]


def x(n):
    return LEFT + (n - XMIN) / (XMAX - XMIN) * (RIGHT - LEFT)


def y(v):
    return BOTTOM - (v - YMIN) / (YMAX - YMIN) * (BOTTOM - TOP)


def tick(n):
    return "0" if n == 0 else f"{n // 1024}K"


def width(s, size):
    return size * sum(0.3 if c in " ()-.,ijlrtf" else 0.68 if c.isupper() else 0.55 for c in s)


def text(px, py, s, size, fill=INK, anchor="start", extra=""):
    return f'<text x="{px:.2f}" y="{py:.2f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{extra}>{escape(s)}</text>'


def marker(shape, cx, cy, color):
    style = f'fill="{color}" stroke="#ffffff" stroke-width="1.5" stroke-linejoin="round"'
    if shape == "circle":
        return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="5" {style}/>'
    if shape == "square":
        return f'<rect x="{cx - 4.43:.2f}" y="{cy - 4.43:.2f}" width="8.86" height="8.86" {style}/>'
    corners = " ".join(f"{px:.2f},{py:.2f}" for px, py in ((cx, cy - 7.27), (cx + 6.3, cy + 3.64), (cx - 6.3, cy + 3.64)))
    return f'<polygon points="{corners}" {style}/>'


def load(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    return sorted((r["n"], r["tg"]) for r in rows)


def render(data):
    present = [s for s in SERIES if s[0] in data]
    drawn = sorted(present, key=lambda s: s[4])
    names = [s[1] for s in present]
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'font-family="{FONT}" role="img" aria-label="Generation speed in tokens per second against input tokens, '
        f'{escape(listed)}">',
        f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        f'<g id="grid" stroke="{GRID}" stroke-width="1" shape-rendering="crispEdges">',
    ]
    for v in YTICKS:
        if TOP < y(v) < BOTTOM:
            out.append(f'<line x1="{LEFT}" y1="{y(v):.2f}" x2="{RIGHT}" y2="{y(v):.2f}"/>')
    for n in XTICKS:
        if LEFT < x(n) < RIGHT:
            out.append(f'<line x1="{x(n):.2f}" y1="{TOP}" x2="{x(n):.2f}" y2="{BOTTOM}"/>')
    out.append("</g>")
    for key, _, color, _, _ in drawn:
        path = " ".join(f"{x(n):.2f},{y(v):.2f}" for n, v in data[key])
        out.append(f'<g id="{key}-line">')
        out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.25" stroke-linejoin="round" stroke-linecap="round"/>')
        out.append("</g>")
    for key, _, color, shape, _ in drawn:
        out.append(f'<g id="{key}-points">')
        out.extend(marker(shape, x(n), y(v), color) for n, v in data[key])
        out.append("</g>")
    out.append('<g id="axes">')
    out.append(f'<g stroke="{FRAME}" stroke-width="1" shape-rendering="crispEdges">')
    out.append(f'<rect x="{LEFT}" y="{TOP}" width="{RIGHT - LEFT}" height="{BOTTOM - TOP}" fill="none"/>')
    for v in YTICKS:
        out.append(f'<line x1="{LEFT - 5}" y1="{y(v):.2f}" x2="{LEFT}" y2="{y(v):.2f}"/>')
    for n in XTICKS:
        out.append(f'<line x1="{x(n):.2f}" y1="{BOTTOM}" x2="{x(n):.2f}" y2="{BOTTOM + 5}"/>')
    out.append("</g>")
    for v in YTICKS:
        out.append(text(LEFT - 9, y(v) + 4, str(v), 12, SOFT, "end"))
    for n in XTICKS:
        out.append(text(x(n), BOTTOM + 21, tick(n), 12, SOFT, "middle"))
    out.append(text((LEFT + RIGHT) / 2, BOTTOM + 48, "Input tokens (tok)", 13, INK, "middle"))
    cy = (TOP + BOTTOM) / 2
    out.append(text(22, cy, "Generation speed (tok/s)", 13, INK, "middle", f' transform="rotate(-90 22 {cy:.2f})"'))
    out.append("</g>")
    w = round(48 + 1.1 * max(width(name, 12) for name in names))
    h = 12 + 20 * len(present)
    lx, ly = RIGHT - 8.5 - w, TOP + 8.5
    out.append('<g id="legend">')
    out.append(f'<rect x="{lx:.2f}" y="{ly}" width="{w}" height="{h}" rx="2" fill="#ffffff" stroke="{EDGE}" stroke-width="1"/>')
    for i, (_, name, color, shape, _) in enumerate(present):
        ry = ly + 16 + 20 * i
        out.append(f'<line x1="{lx + 8:.2f}" y1="{ry}" x2="{lx + 32:.2f}" y2="{ry}" stroke="{color}" stroke-width="2.25" stroke-linecap="round"/>')
        out.append(marker(shape, lx + 20, ry, color))
        out.append(text(lx + 40, ry + 4, name, 12))
    out.append("</g>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or later is required")
    ap = argparse.ArgumentParser(description="Draw figures/speed.svg from the published results.")
    ap.add_argument("--results", default=str(HERE.parent / "results" / "2026-12-19"))
    ap.add_argument("--out", default=str(HERE / "speed.svg"))
    a = ap.parse_args()
    folder = Path(a.results)
    data = {}
    for key, *_ in SERIES:
        path = folder / f"{key}.jsonl"
        points = load(path) if path.is_file() else []
        if points:
            data[key] = points
        else:
            print(f"skipped {path.name} (missing or empty)", file=sys.stderr)
    if not data:
        expected = ", ".join(f"{key}.jsonl" for key, *_ in SERIES)
        raise SystemExit(f"no results to draw in {folder}: expected one or more of {expected}")
    Path(a.out).write_text(render(data), encoding="utf8", newline="\n")
    print(a.out)


if __name__ == "__main__":
    main()
