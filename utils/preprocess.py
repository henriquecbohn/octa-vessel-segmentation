# utils/preprocess.py
"""Organiza os mapas B5 e as máscaras GT_LargeVessel do OCTA-500."""

from pathlib import Path
import argparse
import shutil

from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Copia imagens B5 e máscaras GT_LargeVessel para a estrutura do projeto."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Pasta raiz do OCTA-500 já extraído.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Raiz do repositório. Por padrão, detectada automaticamente.",
    )
    args = parser.parse_args()

    src_images = (
        args.dataset_root
        / "OCTA_6mm_part8"
        / "OCTA_6mm"
        / "Projection Maps"
        / "OCTA(ILM_OPL)"
    )
    src_masks = args.dataset_root / "Label" / "GT_LargeVessel"

    out_images = (
        args.project_root / "data" / "processed" / "OCTA_6mm" / "images"
    )
    out_masks = (
        args.project_root / "data" / "processed" / "OCTA_6mm" / "masks"
    )

    if not src_images.is_dir():
        raise FileNotFoundError(f"Pasta de imagens não encontrada: {src_images}")
    if not src_masks.is_dir():
        raise FileNotFoundError(f"Pasta de máscaras não encontrada: {src_masks}")

    out_images.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)

    subjects = sorted(path.stem for path in src_images.glob("*.bmp"))
    if not subjects:
        raise FileNotFoundError(f"Nenhuma imagem .bmp encontrada em: {src_images}")

    print(f"Mapas de projeção encontrados: {len(subjects)}")
    print(f"IDs: {subjects[0]} até {subjects[-1]}")

    success = 0
    missing_masks = 0

    for subject_id in tqdm(subjects, desc="Copiando arquivos"):
        src_img = src_images / f"{subject_id}.bmp"
        src_mask = src_masks / f"{subject_id}.bmp"

        shutil.copy2(src_img, out_images / src_img.name)

        if src_mask.exists():
            shutil.copy2(src_mask, out_masks / src_mask.name)
            success += 1
        else:
            print(f"Máscara não encontrada: {subject_id}")
            missing_masks += 1

    print("=" * 50)
    print(f"Pares completos: {success}")
    print(f"Imagens sem máscara: {missing_masks}")
    print(f"Imagens copiadas para: {out_images}")
    print(f"Máscaras copiadas para: {out_masks}")


if __name__ == "__main__":
    main()
