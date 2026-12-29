"""Draw the README's figures as SVG, one light and one dark version of each.

``python scripts/make_figures.py`` writes ``docs/figures/<name>_{light,dark}.svg``.
Horizontal bars only, every bar labelled with its value, so no figure depends on colour
alone. The numbers are copied from docs/FINDINGS.md; the finding is named beside each.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "muted": "#666666", "axis": "#d9d9d9",
              "a": "#f47230", "b": "#257de0"},
    "dark": {"bg": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "axis": "#444444",
             "a": "#e76624", "b": "#338ced"},
}
W, LEFT, RIGHT_PAD, BAR_H, ROW = 760, 250, 90, 18, 28


def chart(title: str, subtitle: str, groups: list[list[tuple[str, float, str, str]]],
          legend: list[tuple[str, str]], theme: dict[str, str]) -> str:
    """groups: lists of (label, value, value text, colour key); a gap separates groups."""
    top = 102 if legend else 78
    rows = sum(len(g) for g in groups)
    height = top + rows * ROW + (len(groups) - 1) * 14 + 16
    biggest = max(v for g in groups for _, v, _, _ in g)
    scale = (W - LEFT - RIGHT_PAD) / biggest
    summary = "; ".join(f"{label}: {text}" for g in groups for label, _, text, _ in g)
    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" '
           f'height="{height}" font-family="{FONT}" font-size="13" role="img">'
           f"<title>{escape(title)}. {escape(summary)}</title>"
           f'<rect width="{W}" height="{height}" rx="8" fill="{theme["bg"]}"/>'
           f'<text x="24" y="34" font-size="17" font-weight="600" fill="{theme["ink"]}">{escape(title)}</text>'
           f'<text x="24" y="56" fill="{theme["muted"]}">{escape(subtitle)}</text>')]
    x = 24
    for key, name in legend:
        out.append(f'<rect x="{x}" y="76" width="12" height="12" rx="3" fill="{theme[key]}"/>'
                   f'<text x="{x + 18}" y="86.5" fill="{theme["muted"]}">{escape(name)}</text>')
        x += 18 + 7.2 * len(name) + 24
    out.append(f'<line x1="{LEFT}" y1="{top}" x2="{LEFT}" y2="{height - 16}" stroke="{theme["axis"]}"/>')
    y = top + 6
    for group in groups:
        for label, value, text, key in group:
            w = max(value * scale, 2.0)
            r = min(4.0, w / 2)
            out.append(
                f'<text x="{LEFT - 12}" y="{y + 13.5}" text-anchor="end" fill="{theme["ink"]}">{escape(label)}</text>'
                f'<path d="M{LEFT} {y}h{w - r:.1f}q{r} 0 {r} {r}v{BAR_H - 2 * r}q0 {r} -{r} {r}H{LEFT}z" '
                f'fill="{theme[key]}"/>'
                f'<text x="{LEFT + w + 8:.1f}" y="{y + 13.5}" fill="{theme["ink"]}" font-weight="600">'
                f"{escape(text)}</text>")
            y += ROW
        y += 14
    return "".join(out) + "</svg>\n"


FIGURES = {
    # F1.1
    "timing": {
        "title": "Where a training step's time appears to go",
        "subtitle": "124M model, one H200, same 400 steps timed two ways (ms per step)",
        "legend": [("a", "Plain wall clock"), ("b", "Waiting for the GPU at each edge")],
        "groups": [[("Forward, wall clock", 2.4, "2.4 ms", "a"), ("Forward, synchronised", 26.4, "26.4 ms", "b")],
                [("Backward, wall clock", 4.0, "4.0 ms", "a"), ("Backward, synchronised", 39.3, "39.3 ms", "b")],
                [("Loss read, wall clock", 58.3, "58.3 ms", "a"),
                 ("Loss read, synchronised", 0.04, "0.04 ms", "b")]]},
    # F2.7, F2.11
    "scaling": {
        "title": "DDP scaling efficiency on 4 GPUs",
        "subtitle": "4 x H200 on one node, all GPUs healthy; 100% would be 4 times the 1-GPU rate",
        "legend": [("b", "Weak: same batch per GPU"), ("a", "Strong: same total batch")],
        "groups": [[("30M model, weak", 95, "95%", "b")],
                [("124M model, weak", 92, "92%", "b"), ("124M model, strong", 84, "84%", "a")],
                [("355M model, weak", 88, "88%", "b"), ("355M model, strong", 76, "76%", "a")]]},
    # F2.4, F2.7
    "throttle": {
        "title": "One throttled GPU sets the speed of all four",
        "subtitle": "124M model, weak scaling on 4 GPUs: the same configuration on two nodes",
        "legend": [],
        "groups": [[("Node with one hot GPU", 65, "65% efficiency", "a"),
                 ("Node with four healthy GPUs", 92, "92% efficiency", "b")]]},
    # F3.2
    "fsdp_memory": {
        "title": "Memory each GPU holds between steps",
        "subtitle": "Bytes per model parameter: weight, gradient and AdamW's two running averages",
        "legend": [],
        "groups": [[("One GPU", 16, "16", "a"), ("DDP, default", 20, "20", "a"),
                 ("DDP, bucket view", 16, "16", "a")],
                [("FSDP2, 2 GPUs", 8, "8", "b"), ("FSDP2, 4 GPUs", 4, "4", "b")]]},
    # F5.8
    "network": {
        "title": "Step time by the link between two GPUs",
        "subtitle": "124M model, DDP on 2 GPUs, 498 MB of gradients exchanged per step; lower is better",
        "legend": [],
        "groups": [[("NVLink, same node", 83, "83 ms", "b"),
                 ("InfiniBand, two nodes", 152, "152 ms (one GPU throttled)", "b"),
                 ("Ethernet sockets, two nodes", 4127, "4,127 ms", "a")]]},
}


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in FIGURES.items():
        for mode, theme in THEMES.items():
            (out / f"{name}_{mode}.svg").write_text(chart(theme=theme, **spec))
    print(f"wrote {2 * len(FIGURES)} figures to {out}")


if __name__ == "__main__":
    main()
