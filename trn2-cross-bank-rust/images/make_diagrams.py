#!/usr/bin/env python3
"""Generate the README diagrams (SVG) for trn2-cross-bank-rust.

    python3 images/make_diagrams.py          # writes images/*.svg

The device layout is the measured trn2.3xlarge mapping at LNC=2 (`bank_map`):
    die0: hbm0 <- vnc3, hbm1 <- vnc2        die1: hbm2 <- vnc0, hbm3 <- vnc1
"""
import os

OUT = os.path.dirname(os.path.abspath(__file__))

FONT = "Helvetica, Arial, sans-serif"
INK = "#1f2933"
MUTED = "#616e7c"
DIE_FILL = "#f5f7fa"
DIE_STROKE = "#9aa5b1"
CORE_FILL = "#e3ecfa"
CORE_STROKE = "#4c6fa8"
HBM_FILL = "#ffffff"
HBM_STROKE = "#7b8794"
OK = "#2f9e44"
BAD = "#d6336c"
HOST = "#868e96"
W_COLORS = ["#4263eb", "#f08c00", "#7048e8", "#0ca678", "#e8590c", "#1098ad", "#c2255c", "#5c940d"]

# Column order left to right, with the core that owns each bank at LNC=2.
COLS = [("hbm0", "vnc 3", 0), ("hbm1", "vnc 2", 0), ("hbm2", "vnc 0", 1), ("hbm3", "vnc 1", 1)]


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.items = []

    def add(self, s):
        self.items.append(s)

    def rect(self, x, y, w, h, fill, stroke="none", rx=6, sw=1.5, dash=None, opacity=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{d}/>')

    def text(self, x, y, s, size=14, color=INK, anchor="middle", weight="normal", italic=False):
        st = ' font-style="italic"' if italic else ""
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}"{st}>{s}</text>')

    def path(self, d, color, sw=2.5, dash=None, arrow=True, opacity=1):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#ah-{color[1:]})"' if arrow else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
                 f'stroke-linecap="round" opacity="{opacity}"{da}{mk}/>')

    def cross(self, x, y, r=11, color=BAD):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r + 3}" fill="white" stroke="{color}" stroke-width="2"/>')
        self.add(f'<path d="M{x - r * .55},{y - r * .55} L{x + r * .55},{y + r * .55} M{x + r * .55},{y - r * .55} '
                 f'L{x - r * .55},{y + r * .55}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>')

    def check(self, x, y, r=11, color=OK):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r + 3}" fill="white" stroke="{color}" stroke-width="2"/>')
        self.add(f'<path d="M{x - r * .55},{y} L{x - r * .1},{y + r * .5} L{x + r * .6},{y - r * .5}" '
                 f'fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')

    def save(self, name):
        colors = {OK, BAD, HOST, INK, CORE_STROKE, *W_COLORS}
        defs = "".join(
            f'<marker id="ah-{c[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" '
            f'markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for c in sorted(colors))
        body = "\n".join(self.items)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}">\n<defs>{defs}</defs>\n'
               f'<rect width="100%" height="100%" fill="white"/>\n{body}\n</svg>\n')
        with open(os.path.join(OUT, name), "w") as f:
            f.write(svg)
        print("wrote", name)


class Device:
    """Draws the trn2 device: 2 dies, 4 HBM banks, one logical core above each bank (LNC=2)."""

    def __init__(self, svg, x0=30, y0=60, col_w=170, gap=20, die_gap=50, core_h=46, hbm_h=96,
                 cores=None, show_cores=True, label_pad=34):
        self.s = svg
        self.x0, self.y0 = x0, y0
        self.col_w, self.gap, self.die_gap = col_w, gap, die_gap
        self.core_h, self.hbm_h = core_h, hbm_h
        self.die_w = 2 * col_w + 3 * gap
        self.core_y = y0 + label_pad
        self.hbm_y = self.core_y + (core_h + 26 if show_cores else 0)
        self.die_h = (self.hbm_y - y0) + hbm_h + 18
        self.show_cores = show_cores
        self.cores = cores

    def col_x(self, i):
        die = COLS[i][2]
        dx = self.x0 + die * (self.die_w + self.die_gap)
        return dx + self.gap + (i % 2) * (self.col_w + self.gap)

    def cx(self, i):
        return self.col_x(i) + self.col_w / 2

    def idx(self, hbm):
        return [c[0] for c in COLS].index(hbm)

    def width(self):
        return 2 * self.die_w + self.die_gap

    def draw(self, bank_fill=None, bank_note=None, core_note=None, core_fill=None, dim=()):
        s = self.s
        for die in (0, 1):
            dx = self.x0 + die * (self.die_w + self.die_gap)
            s.rect(dx, self.y0, self.die_w, self.die_h, DIE_FILL, DIE_STROKE, rx=12, sw=1.5)
            s.text(dx + 14, self.y0 + 22, f"die {die}", 14, MUTED, anchor="start", weight="bold")
        for i, (hbm, vnc, _die) in enumerate(COLS):
            x = self.col_x(i)
            op = 0.45 if hbm in dim else 1
            if self.show_cores:
                labels = self.cores[i] if self.cores else [vnc]
                n = len(labels)
                cw = (self.col_w - (n - 1) * 8) / n
                for k, lab in enumerate(labels):
                    if lab is None:
                        continue
                    fill = (core_fill or {}).get(lab, CORE_FILL)
                    s.rect(x + k * (cw + 8), self.core_y, cw, self.core_h, fill, CORE_STROKE, opacity=op)
                    s.text(x + k * (cw + 8) + cw / 2, self.core_y + 20, "core", 11, MUTED)
                    s.text(x + k * (cw + 8) + cw / 2, self.core_y + 37, lab, 14, INK, weight="bold")
                if core_note and hbm in core_note:
                    s.text(x + self.col_w / 2, self.core_y - 7, core_note[hbm], 12, MUTED)
            s.rect(x, self.hbm_y, self.col_w, self.hbm_h, (bank_fill or {}).get(hbm, HBM_FILL), HBM_STROKE,
                   opacity=op)
            s.text(x + 10, self.hbm_y + 19, f"HBM {hbm}", 13, INK, anchor="start", weight="bold")
            if bank_note and hbm in bank_note:
                s.text(x + self.col_w / 2, self.hbm_y + self.hbm_h - 10, bank_note[hbm], 12, MUTED)

    def chips(self, hbm, colors, labels=None, y_off=30, h=34):
        """Weight blocks inside a bank."""
        i = self.idx(hbm)
        x = self.col_x(i) + 10
        w_all = self.col_w - 20
        n = len(colors)
        gap = 4 if n > 1 else 0
        w = (w_all - gap * (n - 1)) / n
        for k, c in enumerate(colors):
            if c is None:
                self.s.rect(x + k * (w + gap), self.hbm_y + y_off, w, h, "white", HBM_STROKE, rx=3, sw=1.2,
                            dash="4 3")
            else:
                self.s.rect(x + k * (w + gap), self.hbm_y + y_off, w, h, c, "none", rx=3)
            if labels and labels[k]:
                self.s.text(x + k * (w + gap) + w / 2, self.hbm_y + y_off + h / 2 + 5, labels[k], 12,
                            "white" if c else MUTED, weight="bold")

    def bank_bottom(self, hbm):
        return self.hbm_y + self.hbm_h

    def under_arc(self, a, b, depth, color, label=None, dash=None, sw=3, lab_dy=0, xa=0, xb=0):
        """Arrow from bank a to bank b, routed under the device."""
        x1, x2 = self.cx(self.idx(a)) + xa, self.cx(self.idx(b)) + xb
        y = self.y0 + self.die_h
        yb = self.bank_bottom(a)
        d = f"M{x1},{yb} C{x1},{y + depth} {x2},{y + depth} {x2},{yb + 6}"
        self.s.path(d, color, sw=sw, dash=dash)
        if label:
            self.s.text((x1 + x2) / 2, y + depth * 0.75 + 4 + lab_dy, label, 12, color, weight="bold")

    def read_arrow(self, core_hbm, bank_hbm, color, dash=None, label=None, core_k=0, ncores=1, lab_dx=0):
        """Arrow from a bank up to a core (the core READS that bank while executing)."""
        ci, bi = self.idx(core_hbm), self.idx(bank_hbm)
        cw = (self.col_w - (ncores - 1) * 8) / ncores
        cxp = self.col_x(ci) + core_k * (cw + 8) + cw / 2
        x2 = self.cx(bi)
        y_core = self.core_y + self.core_h
        if ci == bi:
            self.s.path(f"M{cxp},{self.hbm_y - 2} L{cxp},{y_core + 6}", color, sw=3, dash=dash)
        else:
            self.s.path(f"M{x2},{self.hbm_y - 2} C{x2},{y_core + 22} {cxp},{y_core + 28} {cxp},{y_core + 6}",
                        color, sw=3, dash=dash)
        if label:
            self.s.text((cxp + x2) / 2 + lab_dx, y_core + 16, label, 12, color, weight="bold")


# ---------------------------------------------------------------------------------------------
def overview():
    """What changed in SDK 2.34: two side-by-side devices."""
    s = Svg(1880, 560)
    for p, (title, sdk) in enumerate([("SDK 2.33 and earlier (runtime 2.35)", 0), ("SDK 2.34 (runtime 2.36)", 1)]):
        ox = 30 + p * 940
        s.text(ox + 440, 32, title, 20, INK, weight="bold")
        d = Device(s, x0=ox, y0=56)
        d.draw()
        d.chips("hbm2", [W_COLORS[0]], ["weights"])
        # Copy arrows from hbm2 to the other three banks.
        col = OK if sdk else BAD
        for tgt, depth in (("hbm3", 60), ("hbm1", 105), ("hbm0", 150)):
            d.under_arc("hbm2", tgt, depth, col, dash=None if sdk else "6 5", xa={"hbm3": 30, "hbm1": -10, "hbm0": -40}[tgt])
            x = d.cx(d.idx(tgt))
            y = d.bank_bottom(tgt) + 22
            (s.check if sdk else s.cross)(x + 28, y)
        # Execute arrows: vnc1 (hbm3 die1) reads hbm2; vnc2 (hbm1 die0) reads hbm2.
        d.read_arrow("hbm2", "hbm2", OK)
        d.read_arrow("hbm3", "hbm2", OK if sdk else BAD, dash=None if sdk else "6 5")
        (s.check if sdk else s.cross)(d.cx(d.idx("hbm3")) - 40, d.core_y + d.core_h + 18)
        d.read_arrow("hbm1", "hbm2", BAD, dash="6 5")
        s.cross(d.cx(d.idx("hbm1")) + 45, d.core_y + d.core_h + 22)
        yl = d.y0 + d.die_h + 175
        if sdk:
            s.text(ox + 440, yl, "nrt_tensor_copy: any bank -> any bank (16/16 pairs, ~26.6 GB/s)", 15, OK, weight="bold")
            s.text(ox + 440, yl + 24, "execute with weights in the die-mate bank: works", 15, OK, weight="bold")
            s.text(ox + 440, yl + 48, "weights on the other die: refused at execute, before any DMA", 15, BAD, weight="bold")
        else:
            s.text(ox + 440, yl, "nrt_tensor_copy: same bank only (\"must be allocated on same HBM\")", 15, BAD, weight="bold")
            s.text(ox + 440, yl + 24, "execute with weights in another bank: refused", 15, BAD, weight="bold")
            s.text(ox + 440, yl + 48, "weights on the other die: DMA abort during execute", 15, BAD, weight="bold")
    s.add(f'<line x1="940" y1="20" x2="940" y2="540" stroke="{DIE_STROKE}" stroke-width="1.5" stroke-dasharray="4 6"/>')
    s.save("overview.svg")


def bank_map():
    s = Svg(940, 330)
    s.text(470, 30, "bank_map: which bank and die backs each core (trn2.3xlarge, LNC=2)", 18, INK, weight="bold")
    d = Device(s, y0=50)
    d.draw(bank_note={h: f"PA bit 47 = {die}" for h, _v, die in COLS})
    for i in range(4):
        d.read_arrow(COLS[i][0], COLS[i][0], CORE_STROKE)
    s.text(470, d.y0 + d.die_h + 30, "Core numbers are a permutation of bank numbers: vnc 0 sits on hbm2, not hbm0.", 14, MUTED)
    s.text(470, d.y0 + d.die_h + 52, "Read the bank and die from the tensor's physical address, never from the core index.", 14, MUTED)
    s.save("bank_map.svg")


def bank_matrix():
    data = {}
    path = os.path.join(OUT, "bank_matrix_gbps.txt")
    # Measured on the SDK 2.34 DLAMI (64 MiB, median of 5). src dst GB/s
    measured = """0 0 26.76
0 1 26.57
0 2 26.61
0 3 26.58
1 0 26.74
1 1 26.54
1 2 26.58
1 3 26.54
2 0 26.53
2 1 26.53
2 2 26.75
2 3 26.52
3 0 26.53
3 1 26.59
3 2 26.71
3 3 26.49"""
    for line in measured.splitlines():
        a, b, g = line.split()
        data[(int(a), int(b))] = float(g)
    s = Svg(940, 580)
    s.text(470, 30, "bank_matrix: nrt_tensor_copy between every pair of banks", 18, INK, weight="bold")
    s.text(470, 54, "64 MiB per copy, GB/s, every pair verified byte-exact", 14, MUTED)
    cell, x0, y0 = 92, 300, 120
    die = lambda b: 0 if b < 2 else 1
    for j in range(4):
        s.text(x0 + j * cell + cell / 2, y0 - 12, f"hbm{j}", 14, INK, weight="bold")
        s.text(x0 - 14, y0 + j * cell + cell / 2 + 5, f"hbm{j}", 14, INK, anchor="end", weight="bold")
    s.text(x0 + 2 * cell, y0 - 34, "destination", 13, MUTED)
    s.add(f'<text x="{x0 - 70}" y="{y0 + 2 * cell}" font-family="{FONT}" font-size="13" fill="{MUTED}" '
          f'text-anchor="middle" transform="rotate(-90 {x0 - 70} {y0 + 2 * cell})">source</text>')
    for a in range(4):
        for b in range(4):
            kind = "same" if a == b else ("die" if die(a) == die(b) else "xdie")
            fill = {"same": "#d3f9d8", "die": "#b2f2bb", "xdie": "#8ce99a"}[kind]
            s.rect(x0 + b * cell + 3, y0 + a * cell + 3, cell - 6, cell - 6, fill, "none", rx=6)
            s.text(x0 + b * cell + cell / 2, y0 + a * cell + cell / 2 + 2, f"{data[(a, b)]:.1f}", 17, INK, weight="bold")
            s.text(x0 + b * cell + cell / 2, y0 + a * cell + cell / 2 + 20,
                   {"same": "same bank", "die": "same die", "xdie": "cross-die"}[kind], 11, MUTED)
    # legend
    lx, ly = 720, 150
    for k, (fill, lab) in enumerate([("#d3f9d8", "same bank"), ("#b2f2bb", "other bank, same die"),
                                     ("#8ce99a", "other die")]):
        s.rect(lx, ly + k * 30, 22, 22, fill, "none", rx=4)
        s.text(lx + 32, ly + k * 30 + 16, lab, 13, INK, anchor="start")
    s.text(470, y0 + 4 * cell + 36, "16/16 pairs work. Crossing banks or dies costs nothing measurable on a copy.", 14, OK, weight="bold")
    s.text(470, y0 + 4 * cell + 58, "SDK 2.33 and earlier: only the 4 diagonal cells work.", 14, MUTED)
    s.save("bank_matrix.svg")


def shared_neff():
    s = Svg(940, 500)
    s.text(470, 30, "shared_neff: one loaded NEFF, many models, switch by tensor set", 18, INK, weight="bold")
    # One core and one bank, drawn large.
    cx, cy = 80, 70
    s.rect(cx, cy, 300, 80, CORE_FILL, CORE_STROKE)
    s.text(cx + 150, cy + 30, "core vnc 0", 14, INK, weight="bold")
    s.text(cx + 150, cy + 55, "NEFF loaded ONCE (the program)", 13, MUTED)
    hy = cy + 130
    s.rect(cx, hy, 300, 190, HBM_FILL, HBM_STROKE)
    s.text(cx + 12, hy + 22, "HBM hbm2: 8 models resident", 13, INK, anchor="start", weight="bold")
    for m in range(8):
        r, c = divmod(m, 4)
        x = cx + 14 + c * 70
        y = hy + 38 + r * 72
        s.rect(x, y, 62, 58, W_COLORS[m], "none", rx=5, opacity=1 if m == 5 else 0.55)
        s.text(x + 31, y + 26, f"model {m}", 12, "white", weight="bold")
        s.text(x + 31, y + 44, "64 MiB", 11, "white")
    # selected
    s.rect(cx + 14 + 1 * 70 - 3, hy + 38 + 72 - 3, 68, 64, "none", INK, rx=7, sw=2.5)
    s.path(f"M{cx + 14 + 70 + 31},{hy + 38 + 72 - 6} C{cx + 116},{hy - 20} {cx + 150},{hy - 10} {cx + 150},{cy + 86}", OK, sw=3)
    s.text(cx + 175, hy - 32, "request for model 5:", 13, OK, anchor="start", weight="bold")
    s.text(cx + 175, hy - 14, "bind its tensor set, execute", 13, OK, anchor="start")
    # Right side: reload path
    rx = 520
    s.rect(rx, cy, 340, 80, CORE_FILL, CORE_STROKE, dash="6 4")
    s.text(rx + 170, cy + 30, "the alternative: per request", 14, INK, weight="bold")
    s.text(rx + 170, cy + 55, "nrt_load the NEFF again", 13, MUTED)
    s.rect(rx, hy, 340, 80, "#f1f3f5", HOST)
    s.text(rx + 170, hy + 32, "host memory", 14, INK, weight="bold")
    s.text(rx + 170, hy + 56, "write 64 MiB of weights over PCIe", 13, MUTED)
    s.path(f"M{rx + 170},{hy - 4} L{rx + 170},{cy + 88}", HOST, sw=3, dash="6 5")
    # bars
    by = hy + 125
    s.text(rx, by - 10, "per request, switch + execute (median)", 13, INK, anchor="start", weight="bold")
    scale = 190 / 12.869
    for k, (lab, v, col) in enumerate([("resident switch", 0.265, OK), ("reload + write", 12.869, HOST)]):
        y = by + k * 34
        s.rect(rx, y, max(v * scale, 3), 22, col, "none", rx=3)
        s.text(rx + max(v * scale, 3) + 8, y + 16, f"{v:.2f} ms {lab}", 13, INK, anchor="start")
    s.text(470, 470, "48.6x faster per request. The cost is HBM: every resident model's weights stay on the device.", 14, MUTED)
    s.save("shared_neff.svg")


def replicate():
    s = Svg(940, 520)
    s.text(470, 30, "replicate: write once from the host, copy to the other banks on the device", 18, INK, weight="bold")
    d = Device(s, y0=110)
    d.draw()
    for h in ("hbm0", "hbm1", "hbm2", "hbm3"):
        d.chips(h, [W_COLORS[0]], ["model"])
    for i in range(4):
        d.read_arrow(COLS[i][0], COLS[i][0], OK)
    # host -> hbm2
    hx = d.cx(d.idx("hbm2"))
    s.rect(hx - 70, 44, 140, 40, "#f1f3f5", HOST)
    s.text(hx, 69, "host memory", 14, INK, weight="bold")
    s.path(f"M{hx + 75},{64} C{hx + 120},{64} {hx + 110},{d.hbm_y + 40} {hx + 90},{d.hbm_y + 40}", HOST, sw=3, dash="6 5")
    s.text(hx + 190, 70, "1. host -> hbm2: 12.5 GB/s (PCIe)", 13, HOST, weight="bold")
    for tgt, depth in (("hbm3", 55), ("hbm1", 95), ("hbm0", 135)):
        d.under_arc("hbm2", tgt, depth, OK, xa={"hbm3": 30, "hbm1": -10, "hbm0": -40}[tgt])
    yb = d.y0 + d.die_h + 132
    s.text(470, yb, "2. hbm2 -> the other 3 banks, device to device: 192 MiB in 8.6 ms (23.5 GB/s)", 14, OK, weight="bold")
    s.text(470, yb + 24, "3. All four cores execute from the copy in their own bank: bit-identical output.", 14, INK)
    s.save("replicate.svg")


def striped_gather():
    s = Svg(940, 480)
    s.text(470, 30, "striped_gather: store a model once across the device, gather it on demand", 18, INK, weight="bold")
    d = Device(s, y0=50)
    d.draw(bank_note={"hbm0": "25% of the bytes", "hbm1": "25% of the bytes", "hbm3": "25% of the bytes"})
    q = ["#4263eb", "#f08c00", "#7048e8", "#0ca678"]
    for k, h in enumerate(("hbm0", "hbm1", "hbm2", "hbm3")):
        d.chips(h, [q[k]], [f"quarter {k + 1}"], y_off=26, h=26)
    # landing zone in hbm2
    i = d.idx("hbm2")
    x = d.col_x(i) + 10
    lw = (d.col_w - 20) / 4
    for k in range(4):
        s.rect(x + k * lw, d.hbm_y + 58, lw - 3, 22, q[k], "none", rx=3)
    s.text(d.cx(i), d.hbm_y + 92, "gathered model", 11, MUTED)
    d.read_arrow("hbm2", "hbm2", OK)
    for src, depth, xb in (("hbm3", 55, 30), ("hbm1", 100, -10), ("hbm0", 145, -40)):
        d.under_arc(src, "hbm2", depth, q[d.idx(src)], xb=xb, xa=0)
    s.text(470, d.y0 + d.die_h + 132, "448 MiB gathered in 18.1 ms (25.9 GB/s), output identical to a directly written copy", 14, INK, weight="bold")
    s.text(470, d.y0 + d.die_h + 156, "HBM per model: 448 MiB striped vs 1,792 MiB with a full copy in every bank (about 4x more models resident)", 13, MUTED)
    s.text(470, d.y0 + d.die_h + 178, "Balance stripes by bytes (largest tensor first into the emptiest bank), not round-robin by tensor index.", 13, MUTED)
    s.save("striped_gather.svg")


def peer_read():
    s = Svg(940, 395)
    s.text(470, 30, "peer_read: run on vnc 0 with the weights left in another bank (no copy)", 18, INK, weight="bold")
    cores = [[None], [None], ["vnc 0"], [None]]
    d = Device(s, y0=52, cores=cores, label_pad=56)
    d.draw(core_fill={"vnc 0": "#c5d8f7"})
    for h, ok in (("hbm2", True), ("hbm3", True), ("hbm1", False), ("hbm0", False)):
        d.chips(h, [W_COLORS[0] if ok else "#adb5bd"], ["weights"])
    cl = d.col_x(2)
    cr = cl + d.col_w
    cym = d.core_y + d.core_h / 2
    x0, x1, x3 = d.cx(0), d.cx(1), d.cx(3)
    top = d.hbm_y - 2
    # local
    d.read_arrow("hbm2", "hbm2", OK)
    s.text(d.cx(2) + 10, d.core_y + d.core_h + 18, "local: 1.00x", 12, OK, anchor="start", weight="bold")
    # same die: hbm3 -> vnc0 right edge
    s.path(f"M{x3},{top} L{x3},{cym + 6} Q{x3},{cym} {x3 - 6},{cym} L{cr + 8},{cym}", OK, sw=3)
    s.text(x3, d.core_y - 6, "same die: works, 1.43x", 12, OK, weight="bold")
    # other die: hbm1 -> vnc0 left edge, refused
    s.path(f"M{x1},{top} L{x1},{cym + 6} Q{x1},{cym} {x1 + 6},{cym} L{cl - 8},{cym}", BAD, sw=3, dash="6 5")
    s.cross((x1 + cl) / 2 + 20, cym)
    # other die: hbm0 -> over the top into vnc0, refused
    yt = d.core_y - 14
    s.path(f"M{x0},{top} L{x0},{yt + 6} Q{x0},{yt} {x0 + 6},{yt} L{d.cx(2) - 30},{yt} Q{d.cx(2) - 24},{yt} "
           f"{d.cx(2) - 24},{yt + 6} L{d.cx(2) - 24},{d.core_y - 6}", BAD, sw=3, dash="6 5")
    s.cross((x0 + x1) / 2 + 40, yt)
    s.text(x1, cym - 14, "other die: refused", 12, BAD, weight="bold")
    yb = d.y0 + d.die_h + 34
    s.text(470, yb, "A core's DMA engines reach both banks on its own die. A bank on the other die is refused at", 14, INK)
    s.text(470, yb + 22, "execute (NRT_INVALID) before any DMA starts: copy across dies first (see replicate).", 14, INK)
    s.text(470, yb + 46, "Only vnc 0 runs in this example. 1.43x is for this 64 MiB synthetic model; measure yours.", 12, MUTED, italic=True)
    s.save("peer_read.svg")


def one_copy_per_die():
    s = Svg(940, 470)
    s.text(470, 30, "one_copy_per_die: every core served from two copies of the weights (LNC=1, 8 cores)", 18, INK, weight="bold")
    cores = [["vnc 6", "vnc 7"], ["vnc 4", "vnc 5"], ["vnc 0", "vnc 1"], ["vnc 2", "vnc 3"]]
    d = Device(s, y0=50, cores=cores)
    d.draw(bank_note={"hbm0": "no weights", "hbm3": "no weights"})
    d.chips("hbm2", [W_COLORS[0]], ["copy A"])
    d.chips("hbm1", [W_COLORS[0]], ["copy B"])
    for h in ("hbm0", "hbm3"):
        d.chips(h, [None], [""])
    # reads: each core reads its die's copy
    for k in range(2):
        d.read_arrow("hbm2", "hbm2", OK, core_k=k, ncores=2)
        d.read_arrow("hbm1", "hbm1", OK, core_k=k, ncores=2)
        d.read_arrow("hbm3", "hbm2", OK, core_k=k, ncores=2)
        d.read_arrow("hbm0", "hbm1", OK, core_k=k, ncores=2)
    # host -> A, then A -> B cross-die
    d.under_arc("hbm2", "hbm1", 70, CORE_STROKE, label="one cross-die copy: 64 MiB in 2.9 ms (23.4 GB/s)")
    s.text(470, d.y0 + d.die_h + 110, "Copy A is written from the host; copy B is one device-to-device copy to the other die.", 14, INK)
    s.text(470, d.y0 + d.die_h + 132, "Each core binds the copy on its own die, in its own bank or the die-mate bank: 8/8 bit-identical.", 14, INK)
    s.text(470, d.y0 + d.die_h + 156, "2 copies instead of 8 per-core copies. At LNC=2 the same layout serves 4 cores.", 13, MUTED)
    s.save("one_copy_per_die.svg")


if __name__ == "__main__":
    overview()
    bank_map()
    bank_matrix()
    shared_neff()
    replicate()
    striped_gather()
    peer_read()
    one_copy_per_die()
