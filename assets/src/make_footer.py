#!/usr/bin/env python3
"""Footer banner: the same ticket-to-gauge pipeline at a smaller scale with a
tagline, matching make_banner.py's palette/typography. Run `python3
make_footer.py` to regenerate footer-dark.svg / footer-light.svg."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svgtext import Font, GlyphSheet
from make_banner import DARK, LIGHT, FONT_FILES, _num, ticket_icon, gauge_icon

W, H = 1200, 200

TICKET = (60, 110)
CLEAN = (190, 110)
TIME = (320, 110)
ENCODE = (450, 110)
BALANCE = (580, 110)
TRAIN = (730, 110)
GAUGE = (870, 110)


def build(p, mode):
    gs = GlyphSheet()
    fonts = {k: Font(v, f"f-{mode}-{k}") for k, v in FONT_FILES.items()}

    parts = [
        f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'role="img" aria-label="ITSM SLA Breach Prediction footer">'
    ]
    parts.append(
        f'<defs><linearGradient id="{mode}-fv" x1="0" y1="0" x2="0.1" y2="1">'
        f'<stop offset="0" stop-color="{p["bg1"]}"/><stop offset="1" stop-color="{p["bg0"]}"/></linearGradient></defs>'
    )
    parts.append(f'<rect width="{W}" height="{H}" fill="url(#{mode}-fv)"/>')
    parts.append(f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="12" fill="none" stroke="{p["line"]}"/>')

    base = [
        f"M {TICKET[0]+16} {TICKET[1]} H {CLEAN[0]-6}",
        f"M {CLEAN[0]+6} {CLEAN[1]} H {TIME[0]-6}",
        f"M {TIME[0]+6} {TIME[1]} H {ENCODE[0]-6}",
        f"M {ENCODE[0]+6} {ENCODE[1]} H {BALANCE[0]-6}",
    ]
    parts.append(f'<path d="{" ".join(base)}" fill="none" stroke="{p["met"]}" stroke-width="1.6" opacity="0.85"/>')
    parts.append(
        f'<path d="M {BALANCE[0]+6} {BALANCE[1]} H {TRAIN[0]-6}" fill="none" stroke="{p["dash_line"]}" '
        f'stroke-width="1.6" stroke-dasharray="4 4" opacity="0.8"/>'
    )
    parts.append(f'<path d="M {TRAIN[0]+6} {TRAIN[1]} H {GAUGE[0]-18}" fill="none" stroke="{p["met"]}" stroke-width="1.6" opacity="0.85"/>')

    parts.append(ticket_icon(*TICKET, p, scale=0.55))
    for pt, color in ((CLEAN, p["met"]), (TIME, p["met"]), (ENCODE, p["met"])):
        parts.append(f'<circle cx="{pt[0]}" cy="{pt[1]}" r="3.4" fill="{p["node_fill"]}" stroke="{color}" stroke-width="1.2"/>')
    parts.append(f'<circle cx="{BALANCE[0]}" cy="{BALANCE[1]}" r="3.6" fill="{p["node_fill"]}" stroke="{p["met"]}" stroke-width="1.2"/>')
    parts.append(f'<circle cx="{TRAIN[0]}" cy="{TRAIN[1]}" r="3.2" fill="{p["node_fill"]}" stroke="{p["dash_line"]}" stroke-width="1.2"/>')
    parts.append(gauge_icon(GAUGE[0], GAUGE[1], p, scale=0.62))

    tag, _ = gs.text(
        fonts["display_400"],
        "50,000 tickets, engineered into balanced features for a met / breached classifier",
        13, W / 2, H - 34, anchor="middle", attrs=f'fill="{p["sub"]}"',
    )
    parts.append(tag)
    name, _ = gs.text(
        fonts["mono_700"], "ITSM SLA Breach Prediction", 11, W / 2, H - 14,
        anchor="middle", attrs=f'fill="{p["muted"]}"',
    )
    parts.append(name)

    parts.insert(1, f"<defs>{gs.defs_xml()}</defs>")
    parts.append("</svg>")
    return "".join(parts)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(out, exist_ok=True)
    for mode, p in (("dark", DARK), ("light", LIGHT)):
        svg = build(p, mode)
        with open(os.path.join(out, f"footer-{mode}.svg"), "w") as f:
            f.write(svg)
        print(f"wrote footer-{mode}.svg ({len(svg)} bytes)")
