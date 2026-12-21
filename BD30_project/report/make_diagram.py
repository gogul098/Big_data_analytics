"""Draws the BD-30 methodology block diagram -> assets/methodology.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

CRIM, PINK, INK, GREY = "#B5004B", "#FBEAF0", "#222222", "#666666"
fig, ax = plt.subplots(figsize=(11, 7.2), dpi=200)
ax.set_xlim(0, 110); ax.set_ylim(-4, 76); ax.axis("off")


def box(x, y, w, h, title, lines=(), fill=PINK, edge=CRIM, tcol=CRIM):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fill, ec=edge, lw=1.6))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=tcol, family="DejaVu Sans")
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.4 - i * 3.3, ln, ha="center", va="center", fontsize=8.4,
                color=INK, family="DejaVu Sans")


def arrow(x1, y1, x2, y2, label=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 lw=1.5, color=GREY, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2) / 2 + 0.8, (y1 + y2) / 2, label, fontsize=7.8, color=GREY, va="center")


# row 1: data -> preprocessing -> partitioning
box(2, 53, 30, 19, "1. Dataset", ["COCO 2017 (road-scene subset)", "1,000 train / 200 val images",
                                   "8 classes, 5,950 instances", "IDD: planned (full scale)"])
box(40, 53, 30, 19, "2. Preprocessing", ["Filter 8 road-scene classes", "Resize longest side to 320 px",
                                          "Polygon/RLE -> binary masks", "Boxes rescaled, labels 1..8"])
box(78, 53, 30, 19, "3. Partitioning", ["Default: shuffle + round-robin", "Partition-aware (proposed):",
                                         "balance pixels x instances", "+ class mix (Hellinger)"])
arrow(32.8, 62.5, 39.2, 62.5); arrow(70.8, 62.5, 77.2, 62.5)

# shared model
box(34, 34, 42, 15.5, "4. Shared model + training recipe",
    ["Mask R-CNN, MobileNetV3-Large-FPN, 320 px", "COCO-pretrained detector, new mask head",
     "SGD lr 0.02, global batch 8, 8 CPU threads"], fill="#FFFFFF")
arrow(93, 52.2, 76.6, 45, None)

# two framework branches
box(2, 11, 47, 19, "5a. Spark TorchDistributor (Spark 3.5.10)",
    ["Spark barrier stage launches N PyTorch processes", "PyTorch 2.x DDP, gradients via gloo all-reduce",
     "Each worker reads its own partition (local files)", "Configs: 1 (no Spark), 2, 4 workers; 4 + aware"])
box(61, 11, 47, 19, "5b. BigDL Orca 2.4.0 (Spark 3.1.3)",
    ["Estimator.from_torch(backend='spark')", "Spark barrier tasks host TorchRunner workers",
     "PyTorch 1.13 DDP inside BigDL runners", "Configs: 2, 4 workers (default partitioning)"])
arrow(46, 33.4, 30, 30.6); arrow(64, 33.4, 80, 30.6)

# evaluation
box(14, -3.5, 82, 12.5, "6. Evaluation and comparison",
    ["Throughput (img/s)  |  time-to-accuracy  |  COCO mAP / mAP50 (boxes, masks)",
     "Loopback bytes (gradient sync)  |  Spark shuffle bytes  |  partition imbalance"],
    fill=CRIM, edge=CRIM, tcol="#FFFFFF")
for t in ax.texts[-2:]:
    t.set_color("#FFFFFF")
arrow(25.5, 10.4, 38, 9.4); arrow(84.5, 10.4, 72, 9.4)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "methodology.png")
plt.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)
