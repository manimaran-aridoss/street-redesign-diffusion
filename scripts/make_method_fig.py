"""Methodology figure for the street-redesign paper.

Usage: python make_method_fig.py PHOTO LABELIDS OUT.pdf [GLOBAL_OUT.png SCENE_OUT.png]
The last two (generated images for the same street from the final run) are
optional; without them the output panels are drawn as labelled placeholders.
"""
import sys
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch

sys.path.insert(0, "/home/claude/work")
import street_redesign as sr

photo_p, lab_p, out_p = sys.argv[1:4]
gen_paths = sys.argv[4:6] if len(sys.argv) >= 6 else None
H, W = 384, 768

photo = cv2.cvtColor(cv2.imread(photo_p), cv2.COLOR_BGR2RGB)
photo = cv2.resize(photo, (W, H), interpolation=cv2.INTER_CUBIC)
lid = cv2.imread(lab_p, cv2.IMREAD_UNCHANGED)
if lid.ndim == 3:
    lid = lid[..., 0]
lab = sr.labelids_to_trainids(cv2.resize(lid, (W, H), interpolation=cv2.INTER_NEAREST))
after, inter, log = sr.redesign(lab, seed=1234)
mask = sr.edit_mask(lab, after, inter)
edge = sr.edge_control(photo, after, inter, mask)
ade = sr.render_ade(after, inter)
cs_before = sr.render_cityscapes(lab)

# intervention overlay on the edited layout (faded layout + strong colours)
ICOL = {1: (0.98, 0.60, 0.10), 2: (0.10, 0.65, 0.20), 3: (0.20, 0.45, 0.95),
        4: (0.85, 0.15, 0.75), 5: (1.0, 1.0, 1.0)}
over = (0.45 * sr.render_cityscapes(after) + 0.55 * 255).astype(np.float32) / 255
for k, c in ICOL.items():
    over[inter == k] = c
zb = cv2.dilate((inter == 5).astype(np.uint8), np.ones((3, 3), np.uint8)) & ~(inter == 5)
over[zb > 0] = (0.1, 0.1, 0.1)
mask_vis = np.where(mask[..., None], np.array([1.0, 0.55, 0.1]), 0.15 + 0.6 * photo / 255 * 0.5)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
FW, FH = 7.0, 4.75
fig = plt.figure(figsize=(FW, FH))
ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")


def box(x, y, w, h, title, col, num):
    ax0.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 fc=col, ec="0.35", lw=0.8))
    ax0.add_patch(plt.Circle((x + 0.14, y + h - 0.14), 0.095, fc="0.2", ec="none"))
    ax0.text(x + 0.14, y + h - 0.142, str(num), color="white", ha="center", va="center",
             fontsize=7, weight="bold")
    ax0.text(x + 0.28, y + h - 0.14, title, ha="left", va="center", fontsize=7.6, weight="bold")


def img(x, y, w, im, label=None, border="0.3"):
    h = w / 2
    a = fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    a.imshow(im, interpolation="bilinear"); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color(border); s.set_linewidth(0.6)
    if label:
        ax0.text(x + w / 2, y - 0.07, label, ha="center", va="top", fontsize=6.4)
    return a


def placeholder(x, y, w, label, sub):
    h = w / 2
    ax0.add_patch(Rectangle((x, y), w, h, fc="0.93", ec="0.45", lw=0.7, ls="--"))
    ax0.text(x + w / 2, y + h / 2, sub, ha="center", va="center", fontsize=6, color="0.4")
    ax0.text(x + w / 2, y - 0.07, label, ha="center", va="top", fontsize=6.4)


def arrow(p, q, rad=0.0, lw=1.3):
    ax0.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=lw, color="0.25",
                                  connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------- top row ----------------
yT, hT = 2.42, 2.25
box(0.05, yT, 1.50, hT, "Input", "#eef2f7", 1)
img(0.15, yT + 1.25, 1.30, photo, "street photograph $x$")
img(0.15, yT + 0.30, 1.30, cs_before, "semantic layout $L$")

box(1.72, yT, 2.05, hT, "Procedural editing", "#e8f0fb", 2)
img(1.85, yT + 0.98, 1.80, over, "edited layout $L'$ + intervention layer $I$")
handles = [Patch(fc=ICOL[k], ec="0.3", lw=0.4, label=n) for k, n in
           [(1, "wider sidewalk"), (2, "street trees"), (3, "cycle lane"), (4, "street lamps"), (5, "zebra crossing")]]
lg = ax0.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.80 / FW, (yT + 0.80) / FH),
                bbox_transform=fig.transFigure, ncol=2, fontsize=5.8, frameon=False,
                handlelength=1.0, handleheight=0.8, columnspacing=0.6, labelspacing=0.25)
ax0.text(1.85, yT + 0.12, "C1: road users never overwritten\nC2: ≥ 50–55% of carriageway kept\nsize scaled by depth $s(y)$",
         fontsize=5.8, va="bottom", ha="left", color="0.15", linespacing=1.25)

box(3.94, yT, 3.01, hT, "Conditions in the controller’s label space", "#eaf6ec", 3)
w3 = 0.90
img(4.04, yT + 1.25, w3, ade, "$c_{seg}$: ADE20K colours")
img(5.00, yT + 1.25, w3, edge, "$c_{edge}$: edges + markings")
img(5.96, yT + 1.25, w3, mask_vis, "edit mask $M$")
ax0.text(4.06, yT + 0.17,
         "• Cityscapes classes mapped to ADE20K (vegetation → tree, lamp → streetlight)\n"
         "• lanes and zebra stripes have no class: drawn as lines in $c_{edge}$\n"
         "• photo edges kept outside $M$ anchor the unchanged street",
         fontsize=5.8, va="bottom", ha="left", color="0.15", linespacing=1.35)

arrow((1.55, yT + hT / 2), (1.72, yT + hT / 2))
arrow((3.77, yT + hT / 2), (3.94, yT + hT / 2))

# ---------------- bottom row ----------------
yB, hB = 0.06, 2.12
box(0.05, yB, 2.55, hB, "Diffusion rendering (no training)", "#fdf1e4", 4)
ax0.add_patch(FancyBboxPatch((0.30, yB + 1.10), 2.05, 0.55, boxstyle="round,pad=0.02,rounding_size=0.05",
                             fc="white", ec="0.4", lw=0.7))
ax0.text(1.325, yB + 1.375, "frozen Stable Diffusion 1.5\n+ ControlNet-Seg ($\\lambda$=1.0) + ControlNet-Edge ($\\lambda$=0.6)",
         ha="center", va="center", fontsize=6.2, linespacing=1.3)
ax0.add_patch(FancyBboxPatch((0.18, yB + 0.18), 1.08, 0.66, boxstyle="round,pad=0.02,rounding_size=0.05",
                             fc="#fff8ef", ec="0.5", lw=0.6))
ax0.text(0.72, yB + 0.51, "global mode\nwhole image\nsampled from noise", ha="center", va="center", fontsize=5.9)
ax0.add_patch(FancyBboxPatch((1.36, yB + 0.18), 1.12, 0.66, boxstyle="round,pad=0.02,rounding_size=0.05",
                             fc="#fff8ef", ec="0.5", lw=0.6))
ax0.text(1.92, yB + 0.51, "scene-preserving mode\ninpaint only inside $M$,\nfeathered paste-back", ha="center", va="center", fontsize=5.9)
arrow((0.95, yB + 1.10), (0.72, yB + 0.86), lw=0.9)
arrow((1.70, yB + 1.10), (1.92, yB + 0.86), lw=0.9)

box(2.77, yB, 2.15, hB, "Redesigned street", "#f3eefb", 5)
if gen_paths:
    g = [cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (W, H)) for p in gen_paths]
    img(2.90, yB + 1.08, 1.90, g[1], "scene-preserving output $\\tilde{x}$")
    img(3.34, yB + 0.24, 1.02, g[0], "global output $\\hat{x}$")
else:
    placeholder(2.90, yB + 1.08, 1.90, "scene-preserving output $\\tilde{x}$", "output from final run")
    placeholder(3.34, yB + 0.24, 1.02, "global output $\\hat{x}$", "final run")

box(5.09, yB, 1.86, hB, "Evaluation (no ground truth)", "#f1f1f1", 6)
ax0.text(5.18, yB + hB - 0.33,
         "Realism: FID, KID\n\n"
         "Layout faithfulness:\n  segmenter mIoU, mIoU$_M$,\n  boundary F1\n\n"
         "Intervention fidelity:\n  IF, IBR, zebra contrast\n\n"
         "Preservation: LPIPS$_u$, SSIM$_u$\n\n"
         "Text alignment: CLIP",
         fontsize=5.9, va="top", ha="left", linespacing=1.15)

arrow((5.45, yT), (5.45, yT - 0.10), lw=0)  # spacer (no-op)
arrow((5.45, yT - 0.0), (1.33, yB + hB + 0.0), rad=0.0)
arrow((2.60, yB + hB / 2), (2.77, yB + hB / 2))
arrow((4.92, yB + hB / 2), (5.09, yB + hB / 2))

fig.savefig(out_p, dpi=600)
fig.savefig(out_p.rsplit(".", 1)[0] + ".png", dpi=300)
print(log)
