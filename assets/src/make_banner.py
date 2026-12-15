#!/usr/bin/env python3
"""Builds banner-dark.svg / banner-light.svg for the ITSM SLA-breach prediction
pipeline README.

Depicts the real, wired pipeline in Sla_breach_training_pipeline.py: a raw
ticket -> null handling -> time-series feature engineering -> categorical
encoding -> leak removal + SMOTE balancing. The SMOTE bar uses the dataset's
actual class split (40,000 met / 10,000 breached -- 80/20, computed from
data/raw/itsm_sla_tickets_dataset_extended.csv). The final stretch (train +
evaluate, in models/ and evaluation/) is drawn with a dashed connector
because full_feature_pipeline() does not call it yet -- that's accurate,
not a design flaw to paper over.

Palette is traffic-light semantics drawn from the subject itself: SLA
met/at-risk/breached is the one color language every ITSM dashboard already
uses, on a graphite NOC-console base. Not decorative -- it's how the
domain already talks.

Edit SMOTE_BEFORE / BREACH_RATE below and run `python3 make_banner.py` to
regenerate.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svgtext import Font, GlyphSheet

W, H = 1200, 320

FS = os.environ.get(
    "FONTSOURCE_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "node_modules", "@fontsource"),
)

FONT_FILES = {
    "display_700": f"{FS}/manrope/files/manrope-latin-700-normal.woff2",
    "display_500": f"{FS}/manrope/files/manrope-latin-500-normal.woff2",
    "display_400": f"{FS}/manrope/files/manrope-latin-400-normal.woff2",
    "mono_700": f"{FS}/space-mono/files/space-mono-latin-700-normal.woff2",
    "mono_400": f"{FS}/space-mono/files/space-mono-latin-400-normal.woff2",
}

# the dataset's real class split (data/raw/itsm_sla_tickets_dataset_extended.csv)
SMOTE_BEFORE = {"met": 40000, "breach": 10000}
BREACH_RATE = 0.20  # 10,000 / 50,000 -- where the gauge needle rests

TICKET = (72, 178)
CLEAN = (250, 178)
TIME = (428, 178)
ENCODE = (606, 178)
BALANCE = (784, 178)
TRAIN = (962, 178)
GAUGE = (1128, 178)

DARK = dict(
    bg0="#11151c", bg1="#161b24",
    grid="rgba(124,134,152,0.045)",
    title="#e8e9ec", sub="#8d96a8", muted="#5b6578",
    met="#35c782", risk="#f5a623", breach="#ef4b5f",
    met_dim="rgba(53,199,130,0.30)",
    node_fill="#11151c", node_stroke="rgba(232,233,236,0.16)",
    line="rgba(232,233,236,0.16)", dash_line="rgba(141,150,168,0.5)",
)
LIGHT = dict(
    bg0="#f2f3f1", bg1="#eceeea",
    grid="rgba(20,24,20,0.05)",
    title="#1a1d22", sub="#555d6b", muted="#8891a0",
    met="#1f9d63", risk="#b97300", breach="#c8324a",
    met_dim="rgba(31,157,99,0.22)",
    node_fill="#ffffff", node_stroke="rgba(20,24,20,0.16)",
    line="rgba(20,24,20,0.14)", dash_line="rgba(85,93,107,0.45)",
)

T = 9.0
T_TICKET = 0.3
T_CLEAN = 1.1
T_TIME = 1.9
T_ENCODE = 2.7
T_BALANCE = 3.5
T_DASH = 5.2       # dashed, manual-step connector fades in slowly
T_TRAIN = 5.7
T_GAUGE = 6.5       # needle sweep settles
T_HOLD = 8.0
T_FADE = 8.7


def pct(t):
    return f"{(t / T) * 100:.2f}%"


def _num(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def ticket_icon(x, y, p, scale=1.0):
    w, h = 40 * scale, 24 * scale
    x0, y0 = x - w / 2, y - h / 2
    r = 5 * scale
    notch = 4.2 * scale
    out = [
        f'<rect x="{_num(x0)}" y="{_num(y0)}" width="{_num(w)}" height="{_num(h)}" rx="{_num(r)}" '
        f'fill="{p["node_fill"]}" stroke="{p["node_stroke"]}" stroke-width="1.4"/>',
        f'<circle cx="{_num(x0)}" cy="{_num(y)}" r="{_num(notch)}" fill="{p["bg0"]}"/>',
        f'<circle cx="{_num(x0+w)}" cy="{_num(y)}" r="{_num(notch)}" fill="{p["bg0"]}"/>',
    ]
    for i in range(4):
        dx = x0 + w * 0.42
        dy = y0 + h * 0.22 + i * h * 0.2
        out.append(f'<line x1="{_num(dx)}" y1="{_num(dy)}" x2="{_num(dx+w*0.16)}" y2="{_num(dy)}" stroke="{p["muted"]}" stroke-width="1.6" stroke-dasharray="2 2"/>')
    return "".join(out)


def gauge_icon(x, y, p, scale=1.0, needle_style=""):
    r = 30 * scale
    import math
    out = []

    def arc(a0, a1, color, width=7):
        x0, y0a = x + r * math.cos(math.radians(a0)), y + r * math.sin(math.radians(a0))
        x1, y1a = x + r * math.cos(math.radians(a1)), y + r * math.sin(math.radians(a1))
        large = 1 if (a1 - a0) > 180 else 0
        return (
            f'<path d="M {_num(x0)} {_num(y0a)} A {_num(r)} {_num(r)} 0 {large} 1 {_num(x1)} {_num(y1a)}" '
            f'fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    # 180deg dial from 180 (left) to 360/0 (right), through -90 (top)
    out.append(arc(180, 228, p["breach"]))
    out.append(arc(228, 258, p["risk"]))
    out.append(arc(258, 360, p["met"]))
    needle_angle = 180 + (1 - BREACH_RATE) * 180
    nx = x + (r - 6) * math.cos(math.radians(needle_angle))
    ny = y + (r - 6) * math.sin(math.radians(needle_angle))
    out.append(f'<circle cx="{_num(x)}" cy="{_num(y)}" r="{_num(r+10)}" fill="none" stroke="{p["line"]}" stroke-width="1"/>')
    out.append(
        f'<g style="{needle_style}"><line x1="{_num(x)}" y1="{_num(y)}" x2="{_num(nx)}" y2="{_num(ny)}" '
        f'stroke="{p["title"]}" stroke-width="2.4" stroke-linecap="round"/>'
        f'<circle cx="{_num(x)}" cy="{_num(y)}" r="3.4" fill="{p["title"]}"/></g>'
    )
    return "".join(out)


def build(p, mode):
    gs = GlyphSheet()
    fonts = {k: Font(v, f"{mode}-{k}") for k, v in FONT_FILES.items()}
    kf_blocks = []

    parts = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'role="img" aria-labelledby="t d">'
        f'<title id="t">ITSM SLA Breach Prediction</title>'
        f"<desc id=\"d\">A raw support ticket moves through null handling, time-series feature "
        f"engineering, categorical encoding and leak removal with SMOTE balancing -- all wired "
        f"automatically -- then, as a separate manual step, into model training and evaluation, "
        f"ending at a gauge showing the met/at-risk/breached split.</desc>"
    ]
    parts.append("<defs>")
    parts.append(
        f'<linearGradient id="{mode}-bgv" x1="0" y1="0" x2="0.1" y2="1">'
        f'<stop offset="0" stop-color="{p["bg1"]}"/><stop offset="1" stop-color="{p["bg0"]}"/></linearGradient>'
    )
    parts.append(
        f'<radialGradient id="{mode}-glow" cx="50%" cy="50%" r="50%">'
        f'<stop offset="0" stop-color="{p["met"]}" stop-opacity="0.55"/>'
        f'<stop offset="1" stop-color="{p["met"]}" stop-opacity="0"/></radialGradient>'
    )
    parts.append("</defs>")

    parts.append(f'<rect width="{W}" height="{H}" fill="url(#{mode}-bgv)"/>')
    grid = []
    for gx in range(0, W, 28):
        grid.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="{H}" stroke="{p["grid"]}" stroke-width="1"/>')
    parts.append(f'<g>{"".join(grid)}</g>')
    parts.append(f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="14" fill="none" stroke="{p["line"]}"/>')

    title_g, _ = gs.text(fonts["display_700"], "ITSM SLA Breach Prediction", 27, 44, 46, attrs=f'fill="{p["title"]}"')
    parts.append(title_g)
    sub_g, _ = gs.text(
        fonts["display_400"],
        "50,000 tickets, engineered into balanced features for a met / breached classifier",
        13.5, 44, 69, attrs=f'fill="{p["sub"]}"',
    )
    parts.append(sub_g)

    base = [
        f"M {TICKET[0]+22} {TICKET[1]} H {CLEAN[0]-9}",
        f"M {CLEAN[0]+9} {CLEAN[1]} H {TIME[0]-9}",
        f"M {TIME[0]+9} {TIME[1]} H {ENCODE[0]-9}",
        f"M {ENCODE[0]+9} {ENCODE[1]} H {BALANCE[0]-9}",
        f"M {BALANCE[0]+9} {BALANCE[1]} H {TRAIN[0]-9}",
        f"M {TRAIN[0]+9} {TRAIN[1]} H {GAUGE[0]-32}",
    ]
    parts.append(f'<path d="{" ".join(base[:-1])}" fill="none" stroke="{p["line"]}" stroke-width="2"/>')
    parts.append(f'<path d="{base[-1]}" fill="none" stroke="{p["line"]}" stroke-width="2" stroke-dasharray="1 7"/>')

    def grow(d, key, start, end, color=None, width=2.4, dash=True, dashed_look=False):
        color = color or p["met"]
        name = f"grow-{mode}-{key}"
        s0, s1, s2, s3 = pct(start), pct(end), pct(T_HOLD), pct(T_FADE)
        dash_css = "stroke-dashoffset: 100;" if dash else ""
        dash_css_end = "stroke-dashoffset: 0;" if dash else ""
        kf_blocks.append(
            f"@keyframes {name} {{0%,{s0} {{ opacity:0; {dash_css} }} {s1} {{ opacity:1; {dash_css_end} }} "
            f"{s2} {{ opacity:1; {dash_css_end} }} {s3},100% {{ opacity:0; {dash_css_end} }} }}"
        )
        extra = ' pathLength="100" stroke-dasharray="100"' if dash else ""
        dasharray_look = ' stroke-dasharray="6 5"' if dashed_look and not dash else ""
        return (
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"{extra}{dasharray_look} '
            f'style="animation: {name} {T}s linear infinite;"/>'
        )

    flash_n = [0]

    def flash_style(t_on, quick=False, tag="a"):
        flash_n[0] += 1
        name = f"flash-{mode}-{tag}-{flash_n[0]}"
        s0 = pct(t_on)
        if quick:
            s1 = pct(min(t_on + 0.4, T_HOLD))
            kf_blocks.append(f"@keyframes {name} {{0%,{s0} {{ opacity:0; }} {s1} {{ opacity:1; }} 100% {{ opacity:0; }} }}")
        else:
            s1, s2, s3 = pct(min(t_on + 0.25, T_HOLD)), pct(T_HOLD), pct(T_FADE)
            kf_blocks.append(
                f"@keyframes {name} {{0%,{s0} {{ opacity:0; }} {s1} {{ opacity:1; }} {s2} {{ opacity:1; }} {s3},100% {{ opacity:0; }} }}"
            )
        return f"animation: {name} {T}s linear infinite;"

    parts.append(grow(f"M {TICKET[0]+22} {TICKET[1]} H {CLEAN[0]-9}", "a", 0, T_TICKET))
    parts.append(grow(f"M {CLEAN[0]+9} {CLEAN[1]} H {TIME[0]-9}", "b", T_TICKET, T_CLEAN))
    parts.append(grow(f"M {TIME[0]+9} {TIME[1]} H {ENCODE[0]-9}", "c", T_CLEAN, T_TIME))
    parts.append(grow(f"M {ENCODE[0]+9} {ENCODE[1]} H {BALANCE[0]-9}", "d", T_TIME, T_ENCODE))
    parts.append(grow(f"M {BALANCE[0]+9} {BALANCE[1]} H {TRAIN[0]-9}", "e", T_ENCODE, T_DASH, color=p["dash_line"], dash=False, dashed_look=True))
    parts.append(grow(f"M {TRAIN[0]+9} {TRAIN[1]} H {GAUGE[0]-32}", "f", T_TRAIN, T_GAUGE, color=p["met"]))

    def ring(pt, r, t_on, quick=True, color=None):
        color = color or p["met"]
        x, y = pt
        g = f'<circle cx="{x}" cy="{y}" r="{r}" fill="{p["node_fill"]}" stroke="{p["node_stroke"]}" stroke-width="1.3"/>'
        g += f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{color}" stroke-width="1.6" style="{flash_style(t_on)}"/>'
        return g

    parts.append(ticket_icon(*TICKET, p))
    lab, _ = gs.text(fonts["mono_700"], "raw ticket", 11, TICKET[0], TICKET[1] - 24, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    lab2, _ = gs.text(fonts["display_400"], "CSV, 35 cols", 9.5, TICKET[0], TICKET[1] + 28, anchor="middle", attrs=f'fill="{p["muted"]}"')
    parts.append(lab2)

    parts.append(ring(CLEAN, 8, T_TICKET))
    lab, _ = gs.text(fonts["mono_700"], "null handling", 11, CLEAN[0], CLEAN[1] - 20, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)

    parts.append(ring(TIME, 8, T_CLEAN))
    lab, _ = gs.text(fonts["mono_700"], "time features", 11, TIME[0], TIME[1] - 20, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    # tiny cyclical-encoding squiggle (hour_sin / hour_cos)
    sq = []
    for i in range(17):
        xx = TIME[0] - 16 + i * 2
        yy = TIME[1] + 24 + 5 * __import__("math").sin(i * 0.8)
        sq.append(f"{_num(xx)},{_num(yy)}")
    parts.append(f'<polyline points="{" ".join(sq)}" fill="none" stroke="{p["muted"]}" stroke-width="1.3" opacity="0.85"/>')

    parts.append(ring(ENCODE, 8, T_TIME))
    lab, _ = gs.text(fonts["mono_700"], "encode", 11, ENCODE[0], ENCODE[1] - 20, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)

    # BALANCE node + SMOTE before/after mini-bars (real 40k/10k -> balanced)
    parts.append(ring(BALANCE, 8.5, T_TIME + 0.2))
    lab, _ = gs.text(fonts["mono_700"], "leak removal + SMOTE", 11, BALANCE[0], BALANCE[1] - 38, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    bw, bh, gap = 34, 7, 10
    total = SMOTE_BEFORE["met"] + SMOTE_BEFORE["breach"]
    before_y = BALANCE[1] + 24
    after_y = BALANCE[1] + 38
    met_w = bw * SMOTE_BEFORE["met"] / total
    breach_w = bw * SMOTE_BEFORE["breach"] / total
    bx0 = BALANCE[0] - bw / 2
    smote_g = (
        f'<g style="{flash_style(T_ENCODE + 0.1, tag="s")}">'
        f'<rect x="{_num(bx0)}" y="{_num(before_y)}" width="{_num(met_w)}" height="{bh}" fill="{p["met"]}"/>'
        f'<rect x="{_num(bx0+met_w)}" y="{_num(before_y)}" width="{_num(breach_w)}" height="{bh}" fill="{p["breach"]}"/>'
        f'<rect x="{_num(bx0)}" y="{_num(after_y)}" width="{_num(bw/2)}" height="{bh}" fill="{p["met"]}"/>'
        f'<rect x="{_num(bx0+bw/2)}" y="{_num(after_y)}" width="{_num(bw/2)}" height="{bh}" fill="{p["breach"]}"/>'
        "</g>"
    )
    parts.append(smote_g)
    lab, _ = gs.text(fonts["display_400"], "40k/10k, then balanced", 9, BALANCE[0], BALANCE[1] + 54, anchor="middle", attrs=f'fill="{p["muted"]}"')
    parts.append(lab)

    # TRAIN node -- a separate, manual step
    parts.append(ring(TRAIN, 8, T_DASH, color=p["dash_line"]))
    lab, _ = gs.text(fonts["mono_700"], "train + evaluate", 11, TRAIN[0], TRAIN[1] - 20, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    lab2, _ = gs.text(fonts["display_400"], "RF / XGB, grid search, ROC-AUC", 9.5, TRAIN[0], TRAIN[1] + 26, anchor="middle", attrs=f'fill="{p["muted"]}"')
    parts.append(lab2)
    manual_lab, _ = gs.text(fonts["display_400"], "not yet called from the pipeline", 9, TRAIN[0], TRAIN[1] + 40, anchor="middle", attrs=f'fill="{p["muted"]}"')
    parts.append(manual_lab)

    # GAUGE node
    needle_style = flash_style(T_GAUGE, tag="n")
    parts.append(f'<circle cx="{GAUGE[0]}" cy="{GAUGE[1]}" r="36" fill="url(#{mode}-glow)" style="{flash_style(T_GAUGE, quick=True, tag="g")}"/>')
    parts.append(gauge_icon(GAUGE[0], GAUGE[1], p, needle_style=needle_style))
    lab, _ = gs.text(fonts["mono_700"], "met / breached", 11, GAUGE[0], GAUGE[1] + 42, anchor="middle", attrs=f'fill="{p["sub"]}"')
    parts.append(lab)
    lab2, _ = gs.text(fonts["display_400"], "80% / 20% split", 9.5, GAUGE[0], GAUGE[1] + 56, anchor="middle", attrs=f'fill="{p["muted"]}"')
    parts.append(lab2)

    # legend
    lx, ly = 44, H - 20
    for name, color, dashed in (("automatic pipeline", p["met"], False), ("manual step", p["dash_line"], True)):
        if dashed:
            parts.append(f'<line x1="{lx-4}" y1="{ly-4}" x2="{lx+10}" y2="{ly-4}" stroke="{color}" stroke-width="2" stroke-dasharray="3 3"/>')
        else:
            parts.append(f'<circle cx="{lx}" cy="{ly-4}" r="4" fill="{color}"/>')
        lab, w = gs.text(fonts["display_400"], name, 11, lx + 16, ly, attrs=f'fill="{p["muted"]}"')
        parts.append(lab)
        lx += 16 + w + 28
    right_lab = "pandas · scikit-learn · imbalanced-learn · xgboost · mlflow"
    rg, _ = gs.text(fonts["mono_400"], right_lab, 10.5, W - 40, ly, anchor="end", attrs=f'fill="{p["muted"]}"')
    parts.append(rg)

    defs_xml = f"<defs>{gs.defs_xml()}</defs>"
    parts.insert(1, defs_xml)
    style = (
        "<style>"
        + "".join(kf_blocks)
        + "@media (prefers-reduced-motion: reduce){[style*='animation']{animation:none !important;opacity:1 !important;}}"
        + "</style>"
    )
    parts.insert(2, style)
    parts.append("</svg>")
    return "".join(parts)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(out, exist_ok=True)
    for mode, p in (("dark", DARK), ("light", LIGHT)):
        svg = build(p, mode)
        with open(os.path.join(out, f"banner-{mode}.svg"), "w") as f:
            f.write(svg)
        print(f"wrote banner-{mode}.svg ({len(svg)} bytes)")
