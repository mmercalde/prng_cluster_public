"""s148x: WCAG contrast ratios from the style.css theme variables (dark and light). Stdlib only.
Run: python3 docs/drafts/console_v1/s148x_contrast.py   (dark --synthetic-bg is 'transparent' -> the ground behind it)"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
css = open(os.path.join(ROOT, "observation_console/static/style.css")).read()


def block(sel):
    m = re.search(re.escape(sel) + r"\s*\{(.*?)\}", css, re.S)
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{3,6})", m.group(1)))


def lum(h):
    h = h[1:]
    h = "".join(c * 2 for c in h) if len(h) == 3 else h
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def cr(a, b):
    la, lb = sorted([lum(a), lum(b)], reverse=True)
    return (la + .05) / (lb + .05)


for name, sel in (("dark", ':root, [data-theme="dark"]'), ("light", '[data-theme="light"]')):
    v = block(sel)
    sb = "synthetic-bg" if "synthetic-bg" in v else None
    pairs = [("banner-fg", "banner-bg", "SYNTHETIC banner"),
             ("synthetic-fg", sb or "head-bg", "SYNTHETIC label, card head"),
             ("synthetic-fg", sb or "panel-bg", "SYNTHETIC label, panel"),
             ("state-ok", "head-bg", "state ok, card head"), ("state-warn", "head-bg", "state warn / UNCALIBRATED, head/tile"),
             ("state-ok", "panel-bg", "state ok, panel"), ("state-warn", "panel-bg", "state warn, panel"),
             ("muted", "head-bg", "luck/difference line, tile"), ("button-fg", "head-bg", "card toggle"),
             ("outcome-pending", "panel-bg", "pending"), ("outcome-hit", "panel-bg", "hit"),
             ("outcome-miss", "panel-bg", "miss"), ("outcome-sealed", "panel-bg", "sealed"),
             ("pool-mark", "heat-9", "outer pool outline vs brightest cell"),
             ("pool-mark-inner", "heat-9", "inner pool ring vs brightest cell")]
    for f, b, what in pairs:
        r = cr(v[f], v[b])
        print("%-5s %-40s %s on %s: %5.2f:1 %s" % (name, what, v[f], v[b], r, "FAIL<4.5" if r < 4.5 else ""))
