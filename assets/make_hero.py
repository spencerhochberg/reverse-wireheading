#!/usr/bin/env python3
"""Draw assets/lights-out.svg, the README's hero, from the run's own per-number scores.

  python3 assets/make_hero.py

Reads raw/dell/wire-test-20261130/gate-qwen.json and gate-falcon.json (margin > 0 is the net saying "composite"),
recounts the mistakes both nets share by trial division, and refuses to draw unless the counts equal
results/results-compiled-write.json: 1,172 before, 28 with the proved rule wired in, 1,127 wired into a random place.
Every lit dot is one of those numbers. The animation is CSS keyframes inside the SVG (it plays in an <img>).
Standard library only.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'raw/dell/wire-test-20261130'
OUT = ROOT / 'assets/lights-out.svg'

COLS, ROWS = 200, 100          # the numbers 0..19,999, 200 to a row
T, LEAD, SWEEP, FADE, BACK = 10.0, 1.2, 3.0, 0.45, 0.6   # seconds: cycle, lit hold, sweep, one light's fade, relight
S = 2.8                        # pixels per grid cell
PW, PH = COLS * S, ROWS * S    # one panel
GAP, MX, TOP = 40, 30, 74
W = MX * 2 + PW * 2 + GAP
H = TOP + PH + 96


def is_composite(n):
    return any(n % p == 0 for p in range(2, int(n ** 0.5) + 1))


def both_wrong(q, f, key):
    out = set()
    for n, a, b in zip(q['n'], q[key], f[key]):
        c = is_composite(n)
        if (a > 0) != c and (b > 0) != c:
            out.add(n)
    return out


def pct(t):
    return f'{100 * t / T:.3f}%'


def row_start(r):
    return LEAD + SWEEP * r / ROWS


def fmt(n):
    return f'{n:,}'


def main():
    q = json.loads((RAW / 'gate-qwen.json').read_text())
    f = json.loads((RAW / 'gate-falcon.json').read_text())
    res = json.loads((ROOT / 'results' / 'results-compiled-write.json').read_text())
    assert q['n'] == f['n'] and len(q['n']) == res['held_out_numbers'] == 11994
    before = both_wrong(q, f, 'margin_before')
    wired = both_wrong(q, f, 'margin_compiled_gate')
    rand = both_wrong(q, f, 'margin_compiled_gate_random_place')
    assert len(before) == res['before']['both_wrong'] == 1172
    assert len(wired) == res['compiled_part_wired_in']['both_wrong'] == 28
    assert len(rand) == res['compiled_part_random_place']['both_wrong'] == 1127
    assert wired <= before and rand <= before
    assert not any(is_composite(n) for n in wired)

    css = [
        "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;fill:#e9ecef}",
        '.h{font-size:17px;font-weight:600}.c{fill:#5fe3ee}.d{fill:#9aa3ad}',
        '.big{font-size:44px;font-weight:700;fill:#ffb547}.of{font-size:15px;fill:#9aa3ad}',
        '.g{fill:#ffb547;opacity:.28}.k{fill:#ffc56b}.e{fill:#96682a;opacity:.62}',
        f'.sw{{animation:sw {T}s linear infinite;opacity:0}}',
        f'@keyframes sw{{0%,{pct(LEAD - .01)}{{opacity:0;transform:translateY(0)}}{pct(LEAD)}{{opacity:1;transform:translateY(0)}}'
        f'{pct(LEAD + SWEEP)}{{opacity:1;transform:translateY({PH:.1f}px)}}{pct(LEAD + SWEEP + .01)},100%{{opacity:0;transform:translateY({PH:.1f}px)}}}}',
    ]
    # one fade per row: lit until the sweep reaches the row, out, all relight together at the end of the cycle
    for r in range(ROWS):
        a = row_start(r)
        css.append(f'.r{r}{{animation:k{r} {T}s linear infinite}}'
                   f'@keyframes k{r}{{0%,{pct(a)}{{opacity:1}}{pct(a + FADE)},{pct(T - BACK)}{{opacity:0}}100%{{opacity:1}}}}')

    def counter_steps(keep):
        """Shown count at each step of the sweep, from the data: lights not yet passed, plus the kept ones."""
        steps, marks = [], list(range(0, ROWS + 1, 5))
        for i, r in enumerate(marks):
            lit = sum(1 for n in before if n in keep or n // COLS >= r)
            t0 = LEAD if r == 0 else row_start(r) + FADE
            t1 = row_start(marks[i + 1]) + FADE if i + 1 < len(marks) else T - BACK
            steps.append((lit, 0.0 if r == 0 else t0, t1))
        return steps

    uid = [0]

    def counter(x, y, keep):
        out = []
        for lit, t0, t1 in counter_steps(keep):
            uid[0] += 1
            k = f'n{uid[0]}'
            if t0 == 0.0:
                rule = f'0%,{pct(t1 - .001)}{{opacity:1}}{pct(t1)},{pct(T - BACK + .3)}{{opacity:0}}{pct(T - BACK + .301)},100%{{opacity:1}}'
            else:
                rule = f'0%,{pct(t0 - .001)}{{opacity:0}}{pct(t0)},{pct(t1 - .001)}{{opacity:1}}{pct(t1)},100%{{opacity:0}}'
            css.append(f'.{k}{{animation:{k} {T}s steps(1,end) infinite}}@keyframes {k}{{{rule}}}')
            fin = ' fin' if t1 == T - BACK else ''
            out.append(f'<text class="big {k}{fin}" x="{x}" y="{y}">{fmt(lit)}</text>')
        return ''.join(out)

    css.append('@media (prefers-reduced-motion:reduce){.row{animation:none!important;opacity:0}'
               '.big{animation:none!important;opacity:0}.big.fin{opacity:1}.sw{display:none}}')

    def held_path():
        d = []
        s = .42
        for n in q['n']:
            x, y = n % COLS + .5 - s / 2, n // COLS + .5 - s / 2
            d.append(f'M{x:.2f} {y:.2f}h{s}v{s}h-{s}z')
        return ''.join(d)

    def dots(keep):
        rows = {}
        static = []
        for n in sorted(before):
            x, y = n % COLS + .5, n // COLS + .5
            dot = f'<circle class="g" cx="{x}" cy="{y}" r="1.25"/><circle class="k" cx="{x}" cy="{y}" r=".55"/>'
            if n in keep:
                static.append(dot)
            else:
                rows.setdefault(n // COLS, []).append(dot)
        ghosts = ''.join(f'<circle class="e" cx="{n % COLS + .5}" cy="{n // COLS + .5}" r=".42"/>'
                         for n in sorted(before) if n not in keep)
        lit = ''.join(f'<g class="row r{r}">{"".join(v)}</g>' for r, v in sorted(rows.items()))
        return ghosts + lit + ''.join(static)

    def panel(x0, title_html, keep, end_count, tail):
        return (f'<g transform="translate({x0},0)">'
                f'<text class="h" x="0" y="{TOP - 16}">{title_html}</text>'
                f'<g transform="translate(0,{TOP}) scale({S})"><use href="#held"/>{dots(keep)}</g>'
                f'<rect class="sw" x="0" y="{TOP - 1}" width="{PW}" height="2" fill="#5fe3ee"/>'
                f'{counter(0, TOP + PH + 50, keep)}'
                f'<text class="of" x="{len(fmt(1172)) * 24 + 14}" y="{TOP + PH + 50}">{tail}</text>'
                f'<text class="of" x="0" y="{TOP + PH + 78}">ends at {fmt(end_count)}</text>'
                '</g>')

    body = (panel(0, '<tspan class="c">Proved rule wired in</tspan>, one pass', wired, 28, 'of 1,172 shared mistakes lit')
            + panel(PW + GAP, 'Same wire, <tspan class="d">random place</tspan> (control)', rand, 1127, 'of 1,172 lit'))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="1,172 mistakes two language models share, drawn as lights. With a proved rule wired inside, '
           f'all but 28 go out. Wired into a random place, 1,127 stay lit.">'
           f'<style>{"".join(css)}</style>'
           f'<rect width="{W}" height="{H}" rx="14" fill="#0a0c0f"/>'
           f'<defs><path id="held" fill="#2a313a" d="{held_path()}"/></defs>'
           f'<g transform="translate({MX},0)">'
           + body + '</g></svg>')
    OUT.write_text(svg)
    print(f'{OUT.name}: {len(svg):,} bytes; before {len(before)}, wired {len(wired)}, random {len(rand)}')


if __name__ == '__main__':
    main()
