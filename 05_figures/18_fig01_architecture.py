"""
FLASHNet - Figure 1 (architecture), revised for PMB-122580.
Self-contained; no data needed. Writes fig1_architecture.pdf / .png (300 dpi) to OUT.
Drawn from the trained models' code: 3 input channels, FiLM (dose level, dose rate) in
every residual block, residual 3D U-Net 32-64-128 + 256 bottleneck with additive skips,
Path A (direct FMF head) and Path B (three bounded physiology heads + closed-form
oxygen-depletion layer without trainable weights).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

OUT = ""  # REQUIRED: path
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42,
                     "savefig.dpi": 300, "mathtext.fontset": "dejavusans"})

INK, GRAY = "#222222", "#6b6b6b"
BLUE, BLUE_L, BLUE_B = "#1f5fae", "#e3edf8", "#cfe0f4"
ORANGE, ORANGE_L, ORANGE_T = "#d97a1e", "#fbe3cb", "#8a4a0c"
GREEN, GREEN_L = "#3a7d2c", "#e8f3e4"
RED, RED_L = "#b2182b", "#f8e3e5"

W, H = 7.3, 3.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, fc, ec, lw=0.9, r=0.05, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def txt(x, y, s, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("color", INK)
    ax.text(x, y, s, zorder=6, **kw)


def arrow(x0, y0, x1, y1, c=INK, lw=0.9, ls="-", cs="arc3"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=0.32,head_width=0.16",
                                 mutation_scale=10, color=c, lw=lw, ls=ls, zorder=3,
                                 shrinkA=0, shrinkB=0, connectionstyle=cs))


# ------------------------------------------------------------------ inputs
txt(0.68, 3.48, "Inputs (3 channels)", fontsize=7.6, fontweight="bold", color=BLUE)
inputs = [("CT", "(HU + 1024) / 4095"),
          ("Physical dose", "$D\\,/\\,D_{\\max}$"),
          ("Tissue map", "class index / 11")]
ys = [3.02, 2.42, 1.82]
for (t, sub), y in zip(inputs, ys):
    box(0.08, y-0.24, 1.2, 0.48, BLUE_L, BLUE)
    txt(0.68, y+0.08, t, fontsize=7.8, fontweight="bold")
    txt(0.68, y-0.11, sub, fontsize=6.6, color=GRAY)
box(0.08, 0.62, 1.2, 0.56, ORANGE_L, ORANGE)
txt(0.68, 1.03, "Delivery parameters", fontsize=7.2, fontweight="bold", color=ORANGE_T)
txt(0.68, 0.86, "dose level $d$ / 15", fontsize=6.4, color=ORANGE_T)
txt(0.68, 0.72, "dose rate $\\dot r$ / 500", fontsize=6.4, color=ORANGE_T)
txt(0.68, 0.48, "FiLM conditioning", fontsize=6.6, color=ORANGE_T, style="italic")

# ------------------------------------------------------------------ U-Net
txt(3.20, 3.48, "Residual 3D U-Net (FiLM in every residual block)", fontsize=7.6,
    fontweight="bold", color=BLUE)
levels = [(1.62, 32, 1.55, 2.42), (2.10, 64, 1.15, 2.30), (2.60, 128, 0.80, 2.20),
          (3.14, 256, 0.55, 2.12),
          (3.68, 128, 0.80, 2.20), (4.18, 64, 1.15, 2.30), (4.66, 32, 1.55, 2.42)]
wid = {32: 0.22, 64: 0.26, 128: 0.30, 256: 0.36}
blocks = []
for i, (x, f, h, yc) in enumerate(levels):
    w = wid[f]; y = yc-h/2
    fc = BLUE_B if f == 256 else BLUE_L
    box(x, y, w, h, fc, BLUE, lw=0.9, r=0.03)
    ax.add_patch(Rectangle((x+w*0.62, y), w*0.38, h, fc=ORANGE_L, ec=ORANGE, lw=0.6, zorder=3))
    txt(x+w*0.31, yc, f"{f}", fontsize=7, fontweight="bold", color=BLUE, rotation=90)
    blocks.append((x, y, w, h))
txt(3.32, 1.72, "bottleneck", fontsize=6.4, color=GRAY)

for x, y in zip(ys, ys):
    pass
for y in ys:
    arrow(1.29, y, 1.60, 2.42+(y-2.42)*0.45, c=INK, lw=0.8)

# down / up arrows
for i in range(3):
    x, y, w, h = blocks[i]; nx, ny, nw, nh = blocks[i+1]
    arrow(x+w+0.02, levels[i][3]-0.15, nx-0.02, levels[i+1][3]-0.15, c=BLUE, lw=1.0)
for i in range(3, 6):
    x, y, w, h = blocks[i]; nx, ny, nw, nh = blocks[i+1]
    arrow(x+w+0.02, levels[i][3]-0.15, nx-0.02, levels[i+1][3]-0.15, c=BLUE, lw=1.0, ls=(0, (4, 1.5)))

# additive skips
for i, j in ((0, 6), (1, 5), (2, 4)):
    x, y, w, h = blocks[i]; xd, yd, wd, hd = blocks[j]
    ys_ = y+h-0.08
    ax.plot([x+w+0.03, xd-0.15], [ys_, ys_], color=GRAY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.add_patch(Circle((xd-0.09, ys_), 0.055, fc="white", ec=GRAY, lw=0.8, zorder=4))
    txt(xd-0.09, ys_+0.004, "+", fontsize=7.5, color=GRAY)
    arrow(xd-0.035, ys_, xd+0.005, ys_, c=GRAY, lw=0.8)

# FiLM bus to every block
yb = 0.92
ax.plot([1.28, blocks[-1][0]+blocks[-1][2]*0.81], [yb, yb], color=ORANGE, lw=1.0, zorder=1)
for x, y, w, h in blocks:
    xm = x+w*0.81
    ax.plot([xm, xm], [yb, y], color=ORANGE, lw=0.7, zorder=1)
    ax.add_patch(Circle((xm, yb), 0.025, color=ORANGE, zorder=2))
txt(3.15, 0.78, "$\\mathrm{FiLM}(\\mathbf{h}) = (1+\\gamma)\\odot\\mathbf{h} + \\beta$,   "
    "$[\\gamma, \\beta]$ = linear$(d, \\dot r)$", fontsize=6.8, color=ORANGE_T)

# legend under the backbone
yl = 0.38; xl = 1.62
ax.add_patch(Rectangle((xl, yl-0.04), 0.11, 0.08, fc=BLUE_L, ec=BLUE, lw=0.6))
txt(xl+0.15, yl, "3$^3$ conv + IN + LeakyReLU", fontsize=6.2, ha="left")
xl += 1.38
ax.add_patch(Rectangle((xl, yl-0.04), 0.11, 0.08, fc=ORANGE_L, ec=ORANGE, lw=0.6))
txt(xl+0.15, yl, "FiLM residual block", fontsize=6.2, ha="left")
xl = 1.62; yl2 = 0.18
arrow(xl, yl2, xl+0.13, yl2, c=BLUE, lw=1.0); txt(xl+0.17, yl2, "conv 2$^3$, stride 2", fontsize=6.2, ha="left")
xl += 1.38
arrow(xl, yl2, xl+0.13, yl2, c=BLUE, lw=1.0, ls=(0, (4, 1.5))); txt(xl+0.17, yl2, "transposed conv 2$^3$", fontsize=6.2, ha="left")
xl = 4.35
ax.plot([xl, xl+0.13], [yl, yl], color=GRAY, lw=0.8, ls=(0, (3, 2))); txt(xl+0.17, yl, "additive skip", fontsize=6.2, ha="left")
txt(xl, yl2, "numbers: channels", fontsize=6.2, ha="left", color=GRAY)

# ------------------------------------------------------------------ heads
x0 = blocks[-1][0]+blocks[-1][2]
node = (5.12, 2.42)
arrow(x0+0.02, 2.42, node[0]-0.04, node[1], lw=1.0)
ax.add_patch(Circle(node, 0.04, color=INK, zorder=4))
txt(5.12, 2.58, "features", fontsize=6.2, color=GRAY)

# Path A
XB, WB = 5.30, 1.78; XC = XB+WB/2
box(XB, 2.80, WB, 0.64, GREEN_L, GREEN)
txt(XC, 3.29, "Path A (unconstrained)", fontsize=7.2, fontweight="bold", color=GREEN)
txt(XC, 3.08, "1$^3$ conv + scaled sigmoid", fontsize=6.4)
txt(XC, 2.91, r"$\widehat{\mathrm{FMF}} = 0.5 + 0.5\,\sigma(\cdot)$", fontsize=6.4)
arrow(node[0], node[1], XB-0.01, 3.10, c=GREEN, lw=1.1, cs="arc3,rad=-0.25")

# Path B
box(XB, 1.52, WB, 0.84, RED_L, RED)
txt(XC, 2.22, "Path B (physics-constrained)", fontsize=7.2, fontweight="bold", color=RED)
txt(XC, 2.02, "three 1$^3$ heads, bounded sigmoids:", fontsize=6.4)
txt(XC, 1.84, r"$p\mathrm{O}_2$ [0, 60] mmHg,  $\lambda$ [50, 600] $\mu$m", fontsize=6.1)
txt(XC, 1.66, r"$m$ [0.5, 30] $\mu$M s$^{-1}$", fontsize=6.1)
arrow(node[0], node[1], XB-0.01, 1.98, c=RED, lw=1.1, cs="arc3,rad=0.25")

box(XB, 0.80, WB, 0.56, RED_L, RED)
txt(XC, 1.21, "Oxygen-depletion layer", fontsize=7.0, fontweight="bold", color=RED)
txt(XC, 1.03, "closed form, Eqs (3)-(6)", fontsize=6.4)
txt(XC, 0.89, "no trainable weights", fontsize=6.4, style="italic")
arrow(XC, 1.52, XC, 1.37, c=RED, lw=1.1)

# output
box(XB, 0.10, WB, 0.50, "white", INK, lw=0.9)
txt(XC, 0.44, "Voxel-wise FMF map", fontsize=7.0, fontweight="bold")
txt(XC, 0.24, r"$D_{\mathrm{FED}} = D \times \mathrm{FMF}$", fontsize=6.6)
arrow(XC, 0.80, XC, 0.61, c=RED, lw=1.1)
xr = XB+WB+0.10
ax.plot([XB+WB, xr, xr], [3.12, 3.12, 0.35], color=GREEN, lw=1.1, zorder=2)
arrow(xr, 0.35, XB+WB+0.01, 0.35, c=GREEN, lw=1.1)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig1_architecture.{ext}"), bbox_inches="tight", pad_inches=0.03)
print("written", os.path.join(OUT, "fig1_architecture.pdf"), "and .png")
