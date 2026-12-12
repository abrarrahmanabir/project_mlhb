#!/usr/bin/env python3
"""Generate method_overview.svg (readable, grouped, hand-structured SVG)."""
import math, re, sys
from PIL import ImageFont

OUT = sys.argv[1]
R = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
B = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
_f = {False: ImageFont.truetype(R, 100), True: ImageFont.truetype(B, 100)}
def tw(s, sz, bold=False):
    import html
    return _f[bold].getlength(html.unescape(re.sub(r'<[^>]+>', '', s))) * sz / 100

# ---------------------------------------------------------------- palette
INK, GREY, LGREY = '#222222', '#666666', '#BBBBBB'
HUM, HUM_T, HUM_S = '#3E5C76', '#EEF2F6', '#AFC0D0'
LLM, LLM_D, LLM_T, LLM_S, LLM_F = '#E08A2E', '#A85E12', '#FDF5EC', '#EDC596', '#FBE3C6'
MOD, MOD_T, MOD_S = '#23877D', '#EAF5F3', '#A2D2CB'
STA, STA_T, STA_S = '#6B55A3', '#F3F0F8', '#C5BADF'
G1, G2 = '#2D6DB5', '#C2403A'

W, H = 1600, 560
TITLE, SUB, BODY, EQ, ESUB = 23, 19, 19, 22, 17

warn = []
def T(x, y, s, size=BODY, bold=False, fill=INK, anchor='start', maxw=None,
      italic=False, extra=''):
    if maxw is not None and tw(s, size, bold) > maxw:
        warn.append(f'OVERFLOW {tw(s,size,bold):.0f}>{maxw}: {s}')
    a = f' text-anchor="{anchor}"' if anchor != 'start' else ''
    st = ''
    if size != BODY: st += f' font-size="{size}"'
    if bold: st += ' font-weight="bold"'
    if italic: st += ' font-style="italic"'
    if fill != INK: st += f' fill="{fill}"'
    return f'<text x="{x:g}" y="{y:g}"{a}{st}{extra}>{s}</text>'

def M(s):
    """Tiny math markup -> tspans. $..$ = italic, _{..} = subscript.
    Digits/primes in subscripts stay upright; a small dx is added between an
    italic glyph and a following parenthesis so slanted letters do not touch."""
    pieces = []                       # (text, italic, sub)
    for k, seg in enumerate(re.split(r'\$', s)):
        it = k % 2 == 1
        for j, part in enumerate(re.split(r'_\{([^}]+)\}', seg)):
            if not part: continue
            sub = j % 2 == 1
            pieces.append((part, it and not (sub and part.isdigit()), sub))
    out, low, prev_it = [], False, False
    for text, it, sub in pieces:
        at = ''
        if sub and not low: at += ' dy="5"'
        if not sub and low: at += ' dy="-5"'
        if prev_it and text[0] in '()': at += ' dx="2"'
        if sub: at += f' font-size="{ESUB}"'
        if it: at += ' font-style="italic"'
        out.append(f'<tspan{at}>{text}</tspan>')
        low, prev_it = sub, it
    return ''.join(out)

def rrect(x, y, w, h, r=8, fill='white', stroke=LGREY, sw=1.2, extra=''):
    return (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>')

def person(cx, cy, s=1.0, fill=HUM):
    """Person glyph: head + shoulders, centred at (cx, cy) ~ 22*s tall."""
    return (f'<g fill="{fill}" transform="translate({cx:g},{cy:g}) scale({s:g})">'
            f'<circle cx="0" cy="-6" r="5.2"/>'
            f'<path d="M-9,11 C-9,2 -5,-0.5 0,-0.5 C5,-0.5 9,2 9,11 Z"/></g>')

def chip(cx, cy, s=1.0, col=LLM):
    pins = ''.join(
        f'<line x1="{p}" y1="-13" x2="{p}" y2="-9"/><line x1="{p}" y1="9" x2="{p}" y2="13"/>'
        f'<line x1="-13" y1="{p}" x2="-9" y2="{p}"/><line x1="9" y1="{p}" x2="13" y2="{p}"/>'
        for p in (-4.5, 0, 4.5))
    return (f'<g transform="translate({cx:g},{cy:g}) scale({s:g})" stroke="{col}" '
            f'stroke-width="1.8" stroke-linecap="round" fill="none">'
            f'<rect x="-9" y="-9" width="18" height="18" rx="3" fill="{LLM_F}"/>'
            f'<rect x="-4" y="-4" width="8" height="8" rx="1.2" fill="{col}" stroke="none"/>'
            f'{pins}</g>')

def panel(pid, x, y, w, h, tint, stroke, acc, letter, title, sub):
    return [f'<g id="{pid}">',
            rrect(x, y, w, h, 14, tint, stroke, 1.4),
            f'<text x="{x+18:g}" y="{y+36:g}" font-size="{TITLE}" font-weight="bold">'
            f'<tspan fill="{acc}">({letter})</tspan> {title}</text>',
            T(x + 18, y + 61, sub, SUB, fill=GREY, maxw=w - 36)]

svg = []
P = svg.append

# ---------------------------------------------------------------- layout
PY, PH = 6, 548
PA = (6, 340); PB = (379, 458); PC = (870, 332); PD = (1235, 359)
GAP_ARROWS = [(PA[0]+PA[1], PB[0]), (PB[0]+PB[1], PC[0]), (PC[0]+PC[1], PD[0])]
for a, b in GAP_ARROWS: assert b - a >= 30, (a, b)
assert PD[0] + PD[1] <= W - 6

# =============================================================== panel (a)
x0, w0 = PA; L = x0 + 18; Rr = x0 + w0 - 18; IW = Rr - L
svg += panel('panel-a', x0, PY, w0, PH, HUM_T, HUM_S, HUM, 'a',
             'Human trust game', 'data: Westhoff et al.')
# participants row
P('<g id="a-participants">')
for k, dx in enumerate((0, 15, 30)):
    P(person(L + 12 + dx, 108, 1.15, HUM if k == 1 else '#7D93A8'))
P(T(L + 64, 101, '245 participants', 20, True, maxw=IW - 64))
P(T(L + 64, 124, 'age 8.6–23.4 years', SUB, fill=GREY, maxw=IW - 64))
P('</g>')

# payoff matrix
P('<g id="a-payoff">')
my = 146
P(T(L, my + 16, 'payoff (points)', SUB, fill=GREY))
ty = my + 26; c0, c1 = 92, (IW - 92) / 2
hh, rh = 30, 36
P(rrect(L, ty, IW, hh + 2 * rh, 7, 'white', LGREY, 1.2))
P(f'<path d="M{L},{ty+hh} H{Rr} M{L},{ty+hh+rh} H{Rr} M{L+c0},{ty} V{ty+hh+2*rh} '
  f'M{L+c0+c1:g},{ty} V{ty+hh+2*rh}" stroke="{LGREY}" stroke-width="1" fill="none"/>')
P(T(L + c0 + c1 / 2, ty + 21, 'cooperates', SUB, anchor='middle', fill=GREY, maxw=c1 - 8))
P(T(L + c0 + 1.5 * c1, ty + 21, 'defects', SUB, anchor='middle', fill=GREY, maxw=c1 - 8))
P(T(L + 12, ty + hh + 25, 'Trust', 20, True))
P(T(L + 12, ty + hh + rh + 25, 'Safe', 20, True))
for (r, c, v, hl) in [(0, 0, '3', True), (0, 1, '1', False), (1, 0, '2', False), (1, 1, '2', False)]:
    cx = L + c0 + c1 * (c + 0.5); cy = ty + hh + rh * r + 26
    P(T(cx, cy, v, 22, True, anchor='middle', fill=INK))
P('</g>')

# partner groups
G1SEQ = [1,1,1,0,1,1,1,0,1,1,1,0,1,0,1]
G2SEQ = [0,0,0,1,0,0,0,1,0,0,0,1,0,1,0]
def dots(seq, y, col, shape):
    out, sp = [], (IW - 18) / 14
    for i, v in enumerate(seq):
        cx = L + 9 + i * sp
        f = col if v else 'white'
        if shape == 'circle':
            out.append(f'<circle cx="{cx:.1f}" cy="{y}" r="7" fill="{f}" stroke="{col}" stroke-width="1.6"/>')
        else:
            out.append(f'<rect x="{cx-6.5:.1f}" y="{y-6.5}" width="13" height="13" rx="1.5" '
                       f'fill="{f}" stroke="{col}" stroke-width="1.6"/>')
    return out
def badge(x, y, label, col, shape):
    sym = (f'<circle cx="{x+13}" cy="{y}" r="5" fill="white"/>' if shape == 'circle' else
           f'<rect x="{x+8.5}" y="{y-4.5}" width="9" height="9" rx="1" fill="white"/>')
    return (f'<g>{rrect(x, y-14, 56, 28, 14, col, col, 1)}{sym}'
            f'{T(x+24, y+7, label, 19, True, fill="white")}</g>')

gy = 308
P('<g id="a-groups">')
P(T(L, gy, '15 rounds per group, interleaved', SUB, fill=GREY, maxw=IW))
P(badge(L, gy + 36, 'G1', G1, 'circle'))
P(T(L + 66, gy + 43, 'cooperates 11/15 (73%)', SUB, maxw=IW - 62))
svg += dots(G1SEQ, gy + 76, G1, 'circle')
P(badge(L, gy + 128, 'G2', G2, 'square'))
P(T(L + 66, gy + 135, 'cooperates 4/15 (27%)', SUB, maxw=IW - 62))
svg += dots(G2SEQ, gy + 168, G2, 'square')
# legend
ly = gy + 216
P(f'<circle cx="{L+7}" cy="{ly-6}" r="6.5" fill="{GREY}" stroke="{GREY}" stroke-width="1.4"/>')
P(T(L + 19, ly, 'cooperate', SUB, fill=GREY))
P(f'<circle cx="{L+122}" cy="{ly-6}" r="6.5" fill="white" stroke="{GREY}" stroke-width="1.4"/>')
P(T(L + 134, ly, 'defect', SUB, fill=GREY))
P(T(Rr, ly, 'round →', SUB, fill=GREY, anchor='end'))
P('</g>')
P('</g>')

# =============================================================== panel (b)
x0, w0 = PB; L = x0 + 18; Rr = x0 + w0 - 18; IW = Rr - L
svg += panel('panel-b', x0, PY, w0, PH, LLM_T, LLM_S, LLM_D, 'b',
             'Yoked LLM replay', 'same age persona &amp; G1/G2 schedule')
# yoke row
P('<g id="b-yoke">')
yy = 104
P(person(L + 12, yy, 1.15, HUM))
P(T(L + 30, yy + 7, 'participant <tspan font-style="italic">i</tspan>', 20, True))
lw = tw('participant i', 20, True)
ax0, ax1 = L + 30 + lw + 12, Rr - 140
P(f'<path d="M{ax0:.0f},{yy} H{ax1:.0f}" stroke="{GREY}" stroke-width="1.6" fill="none" '
  f'marker-start="url(#ah-grey-s)" marker-end="url(#ah-grey)"/>')
P(T((ax0 + ax1) / 2, yy - 8, 'yoked', SUB, fill=GREY, anchor='middle'))
P(chip(Rr - 118, yy, 1.0))
P(T(Rr - 100, yy + 7, 'LLM run <tspan font-style="italic">i</tspan>', 20, True))
P('</g>')

# chat stack
P('<g id="b-chat">')
cx0, cw = L, 262
cy = 134
def bubble(x, y, w, lines, fill, stroke, dash=False, bold=False, tail='left', tcol=INK):
    h = 11 + 22 * len(lines)
    d = ' stroke-dasharray="5 3"' if dash else ''
    out = [rrect(x, y, w, h, 9, fill, stroke, 1.3, d)]
    for k, ln in enumerate(lines):
        out.append(T(x + 10, y + 23 + 22 * k, ln, BODY, bold, fill=tcol, maxw=w - 18))
    return out, h
b, h = bubble(cx0, cy, cw, ['system: persona + rules'], '#F4F4F4', '#B5B5B5', dash=True, tcol='#444')
svg += b; ys = cy + h + 7
b, h = bubble(cx0, ys, cw, ['Round 7. Partner from Blue.', 'Trust or Safe?'], 'white', '#9AAABB')
svg += b; yu1 = ys; hu1 = h; ys += h + 7
aw = 74
b, h = bubble(cx0 + cw - aw, ys, aw, ['Trust'], LLM_F, LLM, bold=True, tcol=LLM_D)
svg += b; ya = ys; ha = h
P(chip(cx0 + cw - aw - 24, ys + h / 2, 0.85))
ys += h + 7
b, h = bubble(cx0, ys, cw, ['Partner cooperated.', 'You earned 3 points.'], 'white', '#9AAABB')
svg += b; ys += h
P(T(Rr, ys - 8, '⋯ 30 rounds', SUB, fill=GREY, anchor='end'))
chat_bottom = ys
P('</g>')

# probes
P('<g id="b-probes">')
px = cx0 + cw + 12; pw = Rr - px
pr_h = 12 + 22 * 3
pr_y = yu1 + hu1 / 2 - pr_h / 2 - 22
P(rrect(px, pr_y, pw, pr_h, 8, 'white', LLM, 1.3, ' stroke-dasharray="5 3"'))
for k, ln in enumerate(['side probe:', 'P(coop) 0–100', '(off-history)']):
    P(T(px + 9, pr_y + 23 + 22 * k, ln, SUB, k == 0 and False, fill=LLM_D if k < 2 else GREY, maxw=pw - 14))
P(f'<path d="M{cx0+cw:g},{yu1+hu1/2:g} H{px:g}" stroke="{LLM}" stroke-width="1.3" stroke-dasharray="3 3"/>')
ft_h = 12 + 22 * 2
ft_y = ya + ha / 2 - ft_h / 2 + 18
P(rrect(px, ft_y, pw, ft_h, 8, 'white', LLM, 1.3))
for k, ln in enumerate(['first-token', 'P(Trust)']):
    P(T(px + 9, ft_y + 23 + 22 * k, ln, SUB, fill=LLM_D, maxw=pw - 14))
P(f'<path d="M{cx0+cw:g},{ya+ha/2:g} H{px:g}" stroke="{LLM}" stroke-width="1.3" stroke-dasharray="3 3"/>')
P('</g>')

# conditions
P('<g id="b-conditions">')
ky = chat_bottom + 36
P(T(L, ky, '11 conditions', SUB, True, fill='#444'))
chips = ['main', 'no-feedback', 'loaded (congr.)', 'loaded (incongr.)', 'window 1/5/10',
         'no-persona', 'paraphrase', 'CoT', 'think']
cxp, cyp, chh = L, ky + 10, 28
for c in chips:
    cwid = tw(c, SUB) + 16
    if cxp + cwid > Rr + 0.1:
        cxp = L; cyp += chh + 8
    P(rrect(cxp, cyp, cwid, chh, 14, 'white', LLM_S, 1.2))
    P(T(cxp + cwid / 2, cyp + 20, c, SUB, anchor='middle', fill='#444'))
    cxp += cwid + 6
cond_bottom = cyp + chh
P('</g>')
# footer
P('<g id="b-footer">')
fy = PY + PH - 16 - 34
P(rrect(L, fy, IW, 34, 8, LLM_F, LLM, 1.2))
P(T(L + IW / 2, fy + 23, '8 open LLMs (1.2–4.3B) × 11 cond. × 245 runs', SUB, True,
    fill=LLM_D, anchor='middle', maxw=IW - 10))
P('</g>')
if cond_bottom > fy - 8: warn.append(f'chips overlap footer {cond_bottom} {fy}')
P('</g>')

# =============================================================== panel (c)
x0, w0 = PC; L = x0 + 18; Rr = x0 + w0 - 18; IW = Rr - L
svg += panel('panel-c', x0, PY, w0, PH, MOD_T, MOD_S, MOD, 'c',
             'Cognitive model', 'fit to human &amp; LLM choices')
P('<g id="c-equations">')
eqs = [('update encountered group <tspan font-style="italic">g</tspan>', '$p_{g}$ ← $p_{g}$ + $α$($y$ − $p_{g}$)'),
       ('forget other group <tspan font-style="italic">g</tspan>′', '$p_{g′}$ ← $p_{g′}$ + $φ$($p_{0}$ − $p_{g′}$)'),
       ('choice', 'P(Trust) = $σ$($β$(2$p_{g}$ − 1) + $b$)')]
ey = 84
for lab, eq in eqs:
    P(rrect(L, ey, IW, 66, 8, 'white', MOD_S, 1.2))
    P(T(L + 12, ey + 23, lab, SUB, fill=MOD))
    plain = re.sub(r'_\{([^}]+)\}', r'\1', eq).replace('$', '')
    if tw(plain, EQ) > IW - 24: warn.append(f'EQ overflow {tw(plain,EQ):.0f}: {plain}')
    P(f'<text x="{L+12}" y="{ey+52}" font-size="{EQ}" xml:space="preserve">{M(eq)}</text>')
    ey += 74
P('</g>')

# belief trajectories (simulated sketch)
P('<g id="c-belief-plot">')
seq_order = []
i1 = i2 = 0
for t in range(30):
    if t % 2 == 0: seq_order.append((1, G1SEQ[i1])); i1 += 1
    else: seq_order.append((2, G2SEQ[i2])); i2 += 1
alpha, phi, p0 = 0.22, 0.03, 0.5
p = {1: p0, 2: p0}; tr = {1: [p0], 2: [p0]}
for g, y in seq_order:
    o = 2 if g == 1 else 1
    p[g] += alpha * (y - p[g]); p[o] += phi * (p0 - p[o])
    tr[1].append(p[1]); tr[2].append(p[2])
px0, px1 = L + 44, Rr - 36
py0, py1 = PY + PH - 50, ey + 30   # bottom, top
def X(t): return px0 + (px1 - px0) * t / 30
def Y(v): return py0 - (py0 - py1) * v
P(f'<path d="M{px0},{py1-6} V{py0} H{px1+6}" stroke="#555" stroke-width="1.3" fill="none"/>')
for v in (0, 0.5, 1):
    P(f'<line x1="{px0-4}" y1="{Y(v):.1f}" x2="{px0}" y2="{Y(v):.1f}" stroke="#555" stroke-width="1.2"/>')
    P(T(px0 - 8, Y(v) + 6, {0: '0', 0.5: '.5', 1: '1'}[v], SUB, fill=GREY, anchor='end'))
P(f'<line x1="{px0}" y1="{Y(0.5):.1f}" x2="{px1}" y2="{Y(0.5):.1f}" stroke="#AAAAAA" stroke-width="1" stroke-dasharray="3 3"/>')
P(f'<text x="{L-2}" y="{(py0+py1)/2:.0f}" font-size="{SUB}" fill="{GREY}" text-anchor="middle" '
  f'transform="rotate(-90 {L-2} {(py0+py1)/2:.0f})" dy="6">belief <tspan font-style="italic">p</tspan>'
  f'<tspan dy="4" font-size="{ESUB}" font-style="italic">g</tspan></text>')
P(T((px0 + px1) / 2, py0 + 26, 'round', SUB, fill=GREY, anchor='middle'))
for g, col, dash in ((1, G1, ''), (2, G2, ' stroke-dasharray="7 4"')):
    pts = ' '.join(f'{X(t):.1f},{Y(v):.1f}' for t, v in enumerate(tr[g]))
    P(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2" stroke-linejoin="round"{dash}/>')
ex = X(30)
P(f'<circle cx="{ex:.1f}" cy="{Y(tr[1][-1]):.1f}" r="5" fill="{G1}"/>')
P(T(ex + 9, Y(tr[1][-1]) + 7, 'G1', SUB, True, fill=G1))
P(f'<rect x="{ex-4.5:.1f}" y="{Y(tr[2][-1])-4.5:.1f}" width="9" height="9" fill="{G2}"/>')
P(T(ex + 9, Y(tr[2][-1]) + 7, 'G2', SUB, True, fill=G2))
P('</g>')
P('</g>')

# =============================================================== panel (d)
x0, w0 = PD; L = x0 + 18; Rr = x0 + w0 - 18; IW = Rr - L
svg += panel('panel-d', x0, PY, w0, PH, STA_T, STA_S, STA, 'd',
             'Estimation &amp; comparison', 'same model, two estimators')
P('<g id="d-estimators">')
ey = 84
for lab, eq in (('individual MLE', '$θ_{i}$ = arg max log $L_{i}$($θ$)'),
                ('hierarchical Bayes', '$α_{i}$ ~ Beta($μκ$, (1 − $μ$)$κ$)')):
    P(rrect(L, ey, IW, 66, 8, 'white', STA_S, 1.2))
    P(T(L + 12, ey + 23, lab, SUB, fill=STA))
    P(f'<text x="{L+12}" y="{ey+52}" font-size="{EQ}" xml:space="preserve">{M(eq)}</text>')
    if lab == 'individual MLE':   # circumflex over the leading italic theta
        hx_ = L + 12 + 8.5
        P(f'<path d="M{hx_-4.5:g},{ey+36.5:g} L{hx_:g},{ey+32.5:g} L{hx_+4.5:g},{ey+36.5:g}" '
          f'fill="none" stroke="{INK}" stroke-width="1.4" stroke-linejoin="round"/>')
    ey += 74
P('</g>')

P('<g id="d-density">')
dx0, dx1 = L + 8, Rr - 8
dy0, dy1 = ey + 192, ey + 44   # baseline, top
def beta_pdf(x, a, b):
    return math.exp((a-1)*math.log(x) + (b-1)*math.log(1-x) + math.lgamma(a+b) - math.lgamma(a) - math.lgamma(b))
curves = [('human', HUM, 3.0, 6.0), ('LLM', LLM, 7.0, 3.2)]
mx = max(beta_pdf(x / 200, a, b_) for _, _, a, b_ in curves for x in range(1, 200))
modes = {}
for name, col, a, b_ in curves:
    xs = [i / 200 for i in range(1, 200)]
    pts = [(dx0 + (dx1 - dx0) * x, dy0 - (dy0 - dy1) * beta_pdf(x, a, b_) / mx) for x in xs]
    d = f'M{dx0},{dy0} ' + ' '.join(f'L{u:.1f},{v:.1f}' for u, v in pts) + f' L{dx1},{dy0} Z'
    P(f'<path d="{d}" fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-width="2.2" stroke-linejoin="round"/>')
    m = (a - 1) / (a + b_ - 2)
    modes[name] = (dx0 + (dx1 - dx0) * m, dy0 - (dy0 - dy1) * beta_pdf(m, a, b_) / mx)
P(f'<path d="M{dx0-4},{dy0} H{dx1+4}" stroke="#555" stroke-width="1.3"/>')
P(T(dx0, dy0 + 22, '0', SUB, fill=GREY, anchor='middle'))
P(T(dx1, dy0 + 22, '1', SUB, fill=GREY, anchor='middle'))
P(f'<text x="{(dx0+dx1)/2:.0f}" y="{dy0+24}" font-size="{SUB}" fill="{GREY}" text-anchor="middle">'
  f'population <tspan font-style="italic">α</tspan></text>')
hx, hy = modes['human']; lx, ly_ = modes['LLM']
wy = min(hy, ly_) - 16
P(f'<path d="M{hx:.1f},{wy:.1f} H{lx:.1f}" stroke="{INK}" stroke-width="1.6" '
  f'marker-start="url(#ah-ink-s)" marker-end="url(#ah-ink)"/>')
for xx, yy_ in ((hx, hy), (lx, ly_)):
    P(f'<line x1="{xx:.1f}" y1="{wy+5:.1f}" x2="{xx:.1f}" y2="{yy_-2:.1f}" stroke="#888" stroke-width="1" stroke-dasharray="2 2"/>')
P(f'<text x="{(hx+lx)/2:.1f}" y="{wy-8:.1f}" font-size="21" font-weight="bold" text-anchor="middle">'
  f'<tspan font-style="italic">W</tspan><tspan dy="5" font-size="{ESUB}">1</tspan></text>')
P(T(hx - 4, dy0 - 22, 'human', SUB, True, fill=HUM, anchor='middle'))
P(T(lx + 4, dy0 - 22, 'LLM', SUB, True, fill=LLM_D, anchor='middle'))
P('</g>')

P('<g id="d-also">')
by = dy0 + 76
for k, s in enumerate(['learning curves &amp; discrimination gap', 'belief–behavior consistency']):
    P(f'<circle cx="{L+5}" cy="{by + 28*k - 6}" r="3.5" fill="{STA}"/>')
    P(T(L + 16, by + 28 * k, s, SUB, maxw=IW - 16))
P('</g>')
P('</g>')

# =============================================================== arrows
P('<g id="arrows">')
amid = PY + PH / 2
for a, b in GAP_ARROWS:
    P(f'<path d="M{a+3},{amid} H{b-11}" stroke="#555" stroke-width="3" fill="none"/>')
    P(f'<path d="M{b-1},{amid} L{b-13},{amid-8} L{b-13},{amid+8} Z" fill="#555"/>')
P('</g>')

defs = f'''<defs>
  <marker id="ah-grey" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="{GREY}"/></marker>
  <marker id="ah-grey-s" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M10,1 L1,5 L10,9 Z" fill="{GREY}"/></marker>
  <marker id="ah-ink" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 Z" fill="{INK}"/></marker>
  <marker id="ah-ink-s" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M10,1 L1,5 L10,9 Z" fill="{INK}"/></marker>
</defs>'''

head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'font-family="Helvetica, Arial, sans-serif" font-size="{BODY}" fill="{INK}">\n'
        f'<title>Method overview: human trust game, yoked LLM replay, cognitive model, estimation</title>\n'
        + defs + f'\n<rect id="background" width="{W}" height="{H}" fill="white"/>\n')
body = '\n'.join(s for s in svg if s)
# light pretty-print indentation by group depth
lines, depth = [], 0
for ln in body.split('\n'):
    if ln.startswith('</g>'): depth -= 1
    lines.append('  ' * depth + ln)
    if ln.startswith('<g') and not ln.endswith('</g>'): depth += 1
open(OUT, 'w').write(head + '\n'.join(lines) + '\n</svg>\n')
print('\n'.join(warn) or 'no overflow warnings')
