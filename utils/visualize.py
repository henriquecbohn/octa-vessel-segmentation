# utils/visualize.py
from pathlib import Path
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
IMG_DIR  = os.path.join(PROJECT_ROOT, "data", "processed", "OCTA_6mm", "images")
MASK_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "OCTA_6mm", "masks")

def show_samples(n=4, random_seed=42):
    np.random.seed(random_seed)
    subjects = sorted([f.replace('.bmp', '') for f in os.listdir(IMG_DIR)])
    escolhidos = np.random.choice(subjects, size=n, replace=False)

    fig, axes = plt.subplots(n, 3, figsize=(12, n * 4))
    fig.suptitle("Sanity Check — OCTA(ILM_OPL) | GT_LargeVessel | Overlay", fontsize=14)

    for i, subject_id in enumerate(escolhidos):
        img  = np.array(Image.open(os.path.join(IMG_DIR,  f"{subject_id}.bmp")).convert('L'))
        mask = np.array(Image.open(os.path.join(MASK_DIR, f"{subject_id}.bmp")).convert('L'))

        # Garante mesmo tamanho
        if img.shape != mask.shape:
            mask = np.array(
                Image.fromarray(mask).resize((img.shape[1], img.shape[0]), Image.NEAREST)
            )

        mask_bin = (mask > 127).astype(np.uint8)

        overlay = np.stack([img, img, img], axis=-1)
        overlay[mask_bin == 1] = [255, 50, 50]

        axes[i, 0].imshow(img, cmap='gray')
        axes[i, 0].set_title(f"Sujeito {subject_id} — OCTA(ILM_OPL)")
        axes[i, 0].axis('off')

        axes[i, 1].imshow(mask_bin, cmap='gray')
        axes[i, 1].set_title("GT Large Vessel Mask")
        axes[i, 1].axis('off')

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Overlay (vasos em vermelho)")
        axes[i, 2].axis('off')

        vessel_pct = mask_bin.mean() * 100
        print(f"Sujeito {subject_id}: img={img.shape}, mask={mask.shape}, vasos={vessel_pct:.1f}%")

    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_ROOT, "results", "sanity_check.png"), dpi=150)
    plt.show()
    print("\n✅ Figura salva em results/sanity_check.png")

if __name__ == "__main__":
    show_samples(n=4)