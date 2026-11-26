"""Figures of the manuscript.  python figs.py <data_v2> <final.json> <fig_dir>"""
import sys, os, json, numpy as np
os.environ.setdefault("SOURCE_DATE_EPOCH","1795392000")
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pymupdf
from PIL import Image

DATA, FIG = sys.argv[1:3]; os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "ijdar-hybrid-pdf", "svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, ORANGE, GREEN, RED = "#2a6fb0", "#8a8a8a", "#d9822b", "#3b8f5a", "#b0413e"

def save_all(fig, stem):
    stem = "Fig" + stem[3:stem.index("_")]
    for ext in ("svg", "pdf", "png", "tiff"):
        fig.savefig(f"{FIG}/{stem}.{ext}", dpi=600 if ext in ("png", "tiff") else 300, bbox_inches="tight", facecolor="white", **({"pil_kwargs":{"compression":"tiff_lzw"}} if ext=="tiff" else {}))
    plt.close(fig)

# ---- Figure 1: two header layouts and a page
fig = plt.figure(figsize=(7.2, 3.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 0.8])
for i, (n, lab) in enumerate((("H01", "(a) Layout A"), ("H08", "(b) Layout B"))):
    ax = fig.add_subplot(gs[:, i]); ax.imshow(Image.open(f"{DATA}/{n}_header.png")); ax.set_axis_off(); ax.set_title(lab, fontsize=9)
d = pymupdf.open(f"{DATA}/H02.pdf"); pix = d[0].get_pixmap(dpi=180)
ax = fig.add_subplot(gs[:, 2]); ax.imshow(Image.frombytes("RGB", (pix.width, pix.height), pix.samples)); ax.set_axis_off(); ax.set_title("(c) Page 1 of a report", fontsize=9)
for a in fig.axes[2:]: a.patch.set_edgecolor("black")
fig.tight_layout(); save_all(fig, "fig1_documents")

# ---- Figure 2: pipeline with spatial pairing and validation
fig, ax = plt.subplots(figsize=(7.4, 2.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.set_axis_off()
def box(x, y, w, h, title, sub, edge=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#f3f6fb" if edge == BLUE else "white", ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=8.5, weight="bold"); ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=7, color="#444")
def arr(a, b): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.1))
box(1, 13, 13, 10, "Hybrid PDF", "text layer +\nembedded image", GREY)
box(20, 24, 17, 9, "Text-layer parser", "words with positions")
box(20, 3, 17, 9, "Image extraction", "embedded raster,\nselected scale")
box(42, 3, 17, 9, "OCR", "word boxes and\nconfidence")
box(64, 3, 15, 9, "Labelled pairing", "label → value\n(same line)")
box(64, 24, 15, 9, "Cell assignment", "word → known grid")
box(84, 3, 15, 9, "Header checks", "accept / correct /\nreview", GREEN)
box(84, 24, 15, 9, "Table output", "digital cells", GREEN)
arr((14.5, 20), (19.5, 27)); arr((14.5, 16), (19.5, 8)); arr((37.5, 7.5), (41.5, 7.5)); arr((59.5, 7.5), (63.5, 7.5))
arr((37.5, 28.5), (63.5, 28.5)); arr((79.5, 7.5), (83.5, 7.5)); arr((79.5, 28.5), (83.5, 28.5))
fig.tight_layout(); save_all(fig, "fig2_pipeline")

