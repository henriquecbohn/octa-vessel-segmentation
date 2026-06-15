# analyze_ablation.py
# =============================================================
# Lê o summary_results.csv produzido por train_multiseed_ablation.py
# e responde: "quanto cada politica de augmentation contribuiu?"
#
# O CSV tem UMA linha por (seed, policy). Cada linha ja traz o
# test_dice_mean daquele run (media sobre os sujeitos de teste).
# Aqui agregamos ACIMA das seeds: para cada politica calculamos a
# media dos test_dice_mean e o desvio-padrao ENTRE seeds. Esse
# desvio entre seeds e' justamente o que o multiseed serve para medir
# (o quanto o resultado oscila de uma rodada para outra).
#
# Saidas (em results/multiseed_ablation/):
#   - ablation_by_policy.csv      tabela agregada por politica
#   - ablation_by_policy.png      grafico de barras Dice e IoU
#
# Uso:
#   python analyze_ablation.py
#   python analyze_ablation.py --project_root "C:\\caminho\\octa_segmentation"
#   python analyze_ablation.py --metric dice --show
# =============================================================

from pathlib import Path
import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt


# Ordem fixa das politicas, do baseline ate' a mais completa.
# So' aparecem no grafico as que existirem no CSV.
POLICY_ORDER = ["none", "geometric", "intensity", "geometric_intensity", "full"]

POLICY_LABELS = {
    "none": "Sem aug",
    "geometric": "Geometrica",
    "intensity": "Intensidade",
    "geometric_intensity": "Geo + Intens",
    "full": "Completa",
}


def load_summary(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Nao encontrei o arquivo:\n  {csv_path}\n"
            "Rode primeiro o train_multiseed_ablation.py para gerar o summary_results.csv."
        )

    df = pd.read_csv(csv_path)

    obrigatorias = {"policy", "seed", "test_dice_mean", "test_iou_mean"}
    faltando = obrigatorias - set(df.columns)
    if faltando:
        raise ValueError(
            f"O CSV nao tem as colunas esperadas: {sorted(faltando)}.\n"
            f"Colunas encontradas: {list(df.columns)}"
        )

    return df


def aggregate_by_policy(df):
    """Agrega ACIMA das seeds: media e desvio entre seeds, por politica."""
    grupos = df.groupby("policy")

    linhas = []
    for policy, sub in grupos:
        n = len(sub)
        # desvio entre seeds (ddof=1). Com 1 seed so', o desvio nao existe -> 0.
        def std_seeds(col):
            return float(sub[col].std(ddof=1)) if n > 1 else 0.0

        linhas.append({
            "policy": policy,
            "n_seeds": n,
            "dice_mean": float(sub["test_dice_mean"].mean()),
            "dice_std": std_seeds("test_dice_mean"),
            "iou_mean": float(sub["test_iou_mean"].mean()),
            "iou_std": std_seeds("test_iou_mean"),
        })

    agg = pd.DataFrame(linhas).set_index("policy")

    # Reordena pela ordem logica, mantendo so' o que existe no CSV
    ordem_presente = [p for p in POLICY_ORDER if p in agg.index]
    extras = [p for p in agg.index if p not in POLICY_ORDER]  # politicas desconhecidas, se houver
    agg = agg.loc[ordem_presente + extras]

    # Contribuicao marginal em relacao ao baseline "none" (se existir)
    if "none" in agg.index:
        base_dice = agg.loc["none", "dice_mean"]
        base_iou = agg.loc["none", "iou_mean"]
        agg["delta_dice_vs_none"] = agg["dice_mean"] - base_dice
        agg["delta_iou_vs_none"] = agg["iou_mean"] - base_iou

    return agg


def print_table(agg):
    print("=" * 78)
    print("RESUMO DA ABLACAO  (agregado entre seeds)")
    print("=" * 78)

    tem_delta = "delta_dice_vs_none" in agg.columns

    if tem_delta:
        print(f"{'Politica':<16}{'seeds':>7}{'Dice':>22}{'IoU':>22}{'dDice vs none':>16}")
    else:
        print(f"{'Politica':<16}{'seeds':>7}{'Dice':>22}{'IoU':>22}")
    print("-" * 78)

    for policy, row in agg.iterrows():
        nome = POLICY_LABELS.get(policy, policy)
        dice_str = f"{row['dice_mean']:.4f} +/- {row['dice_std']:.4f}"
        iou_str = f"{row['iou_mean']:.4f} +/- {row['iou_std']:.4f}"
        if tem_delta:
            d = row["delta_dice_vs_none"]
            delta_str = f"{d:+.4f}"
            print(f"{nome:<16}{int(row['n_seeds']):>7}{dice_str:>22}{iou_str:>22}{delta_str:>16}")
        else:
            print(f"{nome:<16}{int(row['n_seeds']):>7}{dice_str:>22}{iou_str:>22}")

    print("-" * 78)

    # Efeito marginal do ElasticTransform: full vs geometric_intensity
    if "full" in agg.index and "geometric_intensity" in agg.index:
        delta_elastic = agg.loc["full", "dice_mean"] - agg.loc["geometric_intensity", "dice_mean"]
        print(f"Efeito marginal do ElasticTransform (full - geo+intens) no Dice: {delta_elastic:+.4f}")

    # Melhor politica por Dice
    melhor = agg["dice_mean"].idxmax()
    print(f"Melhor politica por Dice medio: {POLICY_LABELS.get(melhor, melhor)} "
          f"({agg.loc[melhor, 'dice_mean']:.4f})")
    print("=" * 78)


def plot_bars(agg, out_png, show=False):
    labels = [POLICY_LABELS.get(p, p) for p in agg.index]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ---- Painel 1: Dice ----
    ax = axes[0]
    barras = ax.bar(
        x,
        agg["dice_mean"].values,
        yerr=agg["dice_std"].values,
        capsize=5,
        color="steelblue",
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_title("Dice por politica de augmentation (teste)")
    ax.set_ylabel("Dice medio (entre seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)

    # Linha do baseline "none", se existir, para leitura rapida
    if "none" in agg.index:
        base = agg.loc["none", "dice_mean"]
        ax.axhline(base, color="gray", linestyle="--", linewidth=1,
                   label=f"baseline none ({base:.3f})")
        ax.legend(fontsize=8)

    # Rotulos numericos em cima de cada barra
    for rect, val, err in zip(barras, agg["dice_mean"].values, agg["dice_std"].values):
        ax.text(rect.get_x() + rect.get_width() / 2,
                val + err + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8)

    # Eixo y com folga para os rotulos
    ymin = max(0.0, float(agg["dice_mean"].min()) - 0.05)
    ymax = min(1.02, float((agg["dice_mean"] + agg["dice_std"]).max()) + 0.05)
    ax.set_ylim(ymin, ymax)

    # ---- Painel 2: IoU ----
    ax = axes[1]
    barras = ax.bar(
        x,
        agg["iou_mean"].values,
        yerr=agg["iou_std"].values,
        capsize=5,
        color="indianred",
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_title("IoU por politica de augmentation (teste)")
    ax.set_ylabel("IoU medio (entre seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)

    if "none" in agg.index:
        base = agg.loc["none", "iou_mean"]
        ax.axhline(base, color="gray", linestyle="--", linewidth=1,
                   label=f"baseline none ({base:.3f})")
        ax.legend(fontsize=8)

    for rect, val, err in zip(barras, agg["iou_mean"].values, agg["iou_std"].values):
        ax.text(rect.get_x() + rect.get_width() / 2,
                val + err + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8)

    ymin = max(0.0, float(agg["iou_mean"].min()) - 0.05)
    ymax = min(1.02, float((agg["iou_mean"] + agg["iou_std"]).max()) + 0.05)
    ax.set_ylim(ymin, ymax)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Grafico salvo em: {out_png}")

    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project_root",
        type=str,
        default=str(Path(__file__).resolve().parents[1]),
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Caminho explicito do summary_results.csv (sobrepoe project_root).",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="both",
        choices=["dice", "iou", "both"],
        help="So' afeta a impressao; o grafico sempre mostra Dice e IoU.",
    )
    parser.add_argument("--show", action="store_true", help="Abre a janela do grafico.")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")  # nao precisa de display

    results_dir = os.path.join(args.project_root, "results", "multiseed_ablation")
    csv_path = args.csv or os.path.join(results_dir, "summary_results.csv")

    df = load_summary(csv_path)
    agg = aggregate_by_policy(df)

    print_table(agg)

    out_csv = os.path.join(os.path.dirname(csv_path), "ablation_by_policy.csv")
    agg.to_csv(out_csv)
    print(f"Tabela agregada salva em: {out_csv}")

    out_png = os.path.join(os.path.dirname(csv_path), "ablation_by_policy.png")
    plot_bars(agg, out_png, show=args.show)


if __name__ == "__main__":
    main()
