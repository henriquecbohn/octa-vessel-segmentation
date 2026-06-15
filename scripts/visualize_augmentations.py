# visualize_augmentations.py
# =============================================================
# Mostra, lado a lado, o efeito de cada politica de augmentation
# sobre UMA amostra (imagem + mascara) do dataset OCTA.
#
# Para cada politica desenha a imagem aumentada em tons de cinza
# com a mascara aumentada sobreposta em vermelho translucido, para
# voce ver se a mascara continua acompanhando os vasos depois da
# transformacao.
#
# Tambem imprime os valores unicos da mascara depois de cada
# transformacao. Se aparecer algo fora de {0, 1} (ex.: 0.33, 0.7),
# e' a interpolacao do Rotate/ElasticTransform criando "meio pixel" —
# exatamente o ponto que vale re-binarizar a mascara depois do aug.
#
# As definicoes das politicas vem do proprio train_multiseed_ablation.py
# (fonte unica). Se o import falhar, ha uma copia local identica.
#
# Uso:
#   python visualize_augmentations.py
#   python visualize_augmentations.py --sample_id 10001
#   python visualize_augmentations.py --seed 7 --force
#       (--force coloca p=1.0 em tudo so' para a figura, garantindo
#        que cada efeito apareca; sem --force usa as probabilidades reais)
# =============================================================

from pathlib import Path
import os
import random
import argparse

import numpy as np
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt

import albumentations as A


POLICIES = ["none", "geometric", "intensity", "geometric_intensity", "full"]

POLICY_LABELS = {
    "none": "Original (sem aug)",
    "geometric": "Geometrica",
    "intensity": "Intensidade",
    "geometric_intensity": "Geo + Intensidade",
    "full": "Completa (+ Elastic)",
}


# ------------------------------------------------------------
# Fonte unica: tenta usar a funcao do script de treino.
# Fallback local identico caso o import nao esteja acessivel.
# ------------------------------------------------------------
def _local_get_train_transform(policy, p_force=None):
    """Copia local de get_train_transform. p_force sobrepoe todas as
    probabilidades (usado pelo --force)."""
    def pp(default):
        return default if p_force is None else p_force

    if policy == "none":
        return None

    if policy == "geometric":
        return A.Compose([
            A.Rotate(limit=30, p=pp(0.5)),
            A.HorizontalFlip(p=pp(0.5)),
            A.VerticalFlip(p=pp(0.3)),
        ])

    if policy == "intensity":
        return A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=pp(0.4)),
            A.GaussNoise(p=pp(0.2)),
        ])

    if policy == "geometric_intensity":
        return A.Compose([
            A.Rotate(limit=30, p=pp(0.5)),
            A.HorizontalFlip(p=pp(0.5)),
            A.VerticalFlip(p=pp(0.3)),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=pp(0.4)),
            A.GaussNoise(p=pp(0.2)),
        ])

    if policy == "full":
        return A.Compose([
            A.Rotate(limit=30, p=pp(0.5)),
            A.HorizontalFlip(p=pp(0.5)),
            A.VerticalFlip(p=pp(0.3)),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=pp(0.4)),
            A.GaussNoise(p=pp(0.2)),
            A.ElasticTransform(alpha=1, sigma=50, p=pp(0.2)),
        ])

    raise ValueError(f"Politica desconhecida: {policy}")


def get_transform(policy, force):
    """Sem --force, usa get_train_transform do treino (fonte unica).
    Com --force, usa a copia local com p=1.0."""
    if force:
        return _local_get_train_transform(policy, p_force=1.0)

    try:
        from scripts.train_multiseed_ablation import get_train_transform
        return get_train_transform(policy)
    except Exception:
        return _local_get_train_transform(policy)


def load_sample(img_dir, mask_dir, sample_id):
    img_path = os.path.join(img_dir, f"{sample_id}.bmp")
    mask_path = os.path.join(mask_dir, f"{sample_id}.bmp")

    image = np.array(Image.open(img_path).convert("L"), dtype=np.float32) / 255.0
    mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
    mask = (mask > 127).astype(np.float32)

    return image, mask


def pick_first_id(img_dir):
    ids = sorted(f.replace(".bmp", "") for f in os.listdir(img_dir) if f.endswith(".bmp"))
    if not ids:
        raise FileNotFoundError(f"Nenhum .bmp encontrado em {img_dir}")
    return ids[0]


def overlay(ax, image, mask, title):
    """Imagem em cinza + mascara em vermelho translucido."""
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    red = np.zeros((*mask.shape, 4), dtype=np.float32)
    red[..., 0] = 1.0          # canal R
    red[..., 3] = mask * 0.45  # alpha so' onde ha vaso
    ax.imshow(red)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str,
                        default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--sample_id", type=str, default=None,
                        help="ID da amostra (sem .bmp). Se omitido, usa a primeira.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="Forca p=1.0 em todas as augmentations (so' para a figura).")
    parser.add_argument("--out", type=str, default=None,
                        help="Caminho do PNG de saida.")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")

    img_dir = os.path.join(args.project_root, "data", "processed", "OCTA_6mm", "images")
    mask_dir = os.path.join(args.project_root, "data", "processed", "OCTA_6mm", "masks")

    sample_id = args.sample_id or pick_first_id(img_dir)
    image, mask = load_sample(img_dir, mask_dir, sample_id)

    print(f"Amostra: {sample_id}  | shape {image.shape} | "
          f"img [{image.min():.2f}, {image.max():.2f}] | mask unica {np.unique(mask)}")
    if args.force:
        print("Modo --force: p=1.0 em todas as augmentations (apenas para a figura).")

    fig, axes = plt.subplots(1, len(POLICIES), figsize=(4 * len(POLICIES), 4.2))
    fig.suptitle(
        f"Efeito de cada politica de augmentation — amostra {sample_id}"
        + ("  [p=1.0 forcado]" if args.force else ""),
        fontsize=13,
    )

    for ax, policy in zip(axes, POLICIES):
        # Semente fixa por politica -> figura reproduzivel
        random.seed(args.seed)
        np.random.seed(args.seed)

        transform = get_transform(policy, args.force)

        if transform is None:
            aug_img, aug_mask = image, mask
        else:
            out = transform(image=image, mask=mask)
            aug_img, aug_mask = out["image"], out["mask"]

        uniq = np.unique(np.round(aug_mask, 3))
        binaria = set(uniq.tolist()).issubset({0.0, 1.0})
        flag = "" if binaria else "  <- mascara NAO binaria!"
        print(f"  {policy:<22} mask unica (3 casas): {uniq}{flag}")

        overlay(ax, aug_img, aug_mask, POLICY_LABELS[policy])

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_png = args.out or os.path.join(
        args.project_root, "results", "multiseed_ablation",
        f"augmentation_examples_{sample_id}.png"
    )
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150)
    print(f"Figura salva em: {out_png}")

    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
