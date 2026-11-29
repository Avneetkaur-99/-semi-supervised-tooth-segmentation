import matplotlib.pyplot as plt
import numpy as np

models = [
    "Supervised\n(Full)",
    "Semi-supervised\n(0.90)",
    "Semi-supervised\n(0.95)",
    "Supervised\n(10%)",
    "Semi-supervised\n(10%)"
]

dice = [0.920266, 0.911539, 0.922832, 0.883809, 0.898381]
iou = [0.853645, 0.838092, 0.857626, 0.792027, 0.815733]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(12, 6))
plt.bar(x - width/2, dice, width, label="Dice")
plt.bar(x + width/2, iou, width, label="IoU")

plt.xticks(x, models)
plt.ylabel("Score")
plt.title("Tooth Segmentation: Test Performance Comparison")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.25)
for bars in plt.gca().containers:
    plt.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
plt.tight_layout()

plt.savefig("results_comparison.png", dpi=300)
plt.show()