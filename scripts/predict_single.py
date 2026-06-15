# scripts/predict_single.py
"""Segmenta uma imagem OCTA utilizando um checkpoint da U-Net."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from models.unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(image_path, model, device, threshold=0.5):
    image_original = Image.open(image_path).convert("L")
    original_size = image_original.size

    image_resized = image_original.resize((400, 400), Image.BILINEAR)
    image_array = np.array(image_resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        probability = model(tensor)

    probability_array = probability.squeeze().cpu().numpy()
    binary_mask = (probability_array > threshold).astype(np.float32)

    binary_original = np.array(
        Image.fromarray((binary_mask * 255).astype(np.uint8)).resize(
            original_size, Image.NEAREST
        )
    ) / 255.0

    image_array_original = np.array(image_original, dtype=np.float32) / 255.0
    return image_array_original, probability_array, binary_original


def plot_result(image, probability, binary_mask, output_path, threshold):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(
        "Segmentação de vasos OCTA — U-Net com augmentação",
        fontsize=13,
        fontweight="bold",
    )

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Imagem OCTA")
    axes[0].axis("off")

    heatmap = axes[1].imshow(probability, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Mapa de probabilidade")
    axes[1].axis("off")
    plt.colorbar(heatmap, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(binary_mask, cmap="gray")
    axes[2].set_title(f"Máscara predita\nlimiar = {threshold}")
    axes[2].axis("off")

    overlay = np.stack([image, image, image], axis=-1)
    overlay[binary_mask > 0.5] = [1.0, 0.2, 0.2]
    axes[3].imshow(overlay)
    axes[3].set_title("Sobreposição")
    axes[3].axis("off")

    vessel_percentage = binary_mask.mean() * 100
    fig.text(
        0.5,
        0.01,
        f"Densidade vascular predita: {vessel_percentage:.1f}% | Dispositivo: {DEVICE}",
        ha="center",
        fontsize=9,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Resultado salvo em: {output_path}")
    print(f"Densidade vascular predita: {vessel_percentage:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Segmenta uma imagem OCTA.")
    parser.add_argument("image", type=Path, help="Imagem OCTA a ser segmentada.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "results" / "best_model_r2plus.pth",
        help="Checkpoint da U-Net.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "prediction.png",
        help="Arquivo PNG de saída.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(f"Imagem não encontrada: {args.image}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint não encontrado: {args.checkpoint}")

    print(f"Dispositivo: {DEVICE}")
    print(f"Imagem: {args.image}")
    print(f"Checkpoint: {args.checkpoint}")

    model = UNet(in_channels=1, out_channels=1)
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE))
    model = model.to(DEVICE)

    image, probability, binary_mask = predict(
        args.image, model, DEVICE, args.threshold
    )
    plot_result(
        image,
        probability,
        binary_mask,
        args.output,
        args.threshold,
    )


if __name__ == "__main__":
    main()
