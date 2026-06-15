# train_r2plus.py
# =============================================================
# REGISTRO PARA PAPER:
# Rodada 2+ — BCE+Dice + Aug original + melhorias de estabilidade
# Data: 12/04/2026
#
# IDÊNTICO à Rodada 2 em:
#   - Loss:          BCE + Dice (50/50)       ← não alterado
#   - Augmentation:  Rotation, Flip, Brightness,
#                    GaussNoise, ElasticTransform ← não alterado
#   - Batch size:    4                         ← não alterado
#   - LR:            1e-4                      ← não alterado
#
# MELHORIAS vs Rodada 2:
#   - NUM_EPOCHS:    100  → 150
#   - EARLY_STOPPING: 15 → 20  (mais paciente)
#   - Scheduler:     patience=5 → 8 (LR não cai tão rápido)
#   - Optimizer:     + weight_decay=1e-5 (regularização leve)
#   - Train loop:    + gradient clipping max_norm=1.0
#
# Hipótese: R2 convergiu cedo demais — com mais tempo e
#           estabilidade, a mesma loss e aug podem ir além
#
# Baseline a superar no TESTE:
#   R2: Dice=0.8861  IoU=0.7970  P=0.8836  R=0.8905
# =============================================================

from pathlib import Path
import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

from models.unet import UNet
from utils.dataset import get_dataloaders

# ============================================================
# CONFIGURAÇÕES
# ============================================================
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
IMG_DIR        = os.path.join(PROJECT_ROOT, "data", "processed", "OCTA_6mm", "images")
MASK_DIR       = os.path.join(PROJECT_ROOT, "data", "processed", "OCTA_6mm", "masks")

BATCH_SIZE     = 4
LR             = 1e-4
NUM_EPOCHS     = 150   # era 100
EARLY_STOPPING = 20    # era 15
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT     = os.path.join(PROJECT_ROOT, "results", "best_model_r2plus.pth")
LOG_FILE       = os.path.join(PROJECT_ROOT, "results", "training_log_r2plus.txt")
CURVE_FILE     = os.path.join(PROJECT_ROOT, "results", "training_curves_r2plus.png")


# ============================================================
# LOSS FUNCTIONS — idênticas à R2
# ============================================================
class DiceLoss(nn.Module):
    """
    Dice Loss padrão — simétrica, penaliza FP e FN igualmente.
    Este é o ponto forte da R2: sem viés para Precision ou Recall.
    """
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred   = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    BCE + Dice (50/50) — a loss que venceu todas as outras.
    Não alterar.
    """
    def __init__(self):
        super().__init__()
        self.bce  = nn.BCELoss()
        self.dice = DiceLoss()

    def forward(self, pred, target):
        return self.bce(pred, target) + self.dice(pred, target)


# ============================================================
# MÉTRICAS
# ============================================================
def dice_coefficient(pred, target, threshold=0.5, smooth=1e-6):
    pred_bin     = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    return ((2.0 * intersection + smooth) /
            (pred_bin.sum() + target.sum() + smooth)).item()


def iou_score(pred, target, threshold=0.5, smooth=1e-6):
    pred_bin     = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    union        = pred_bin.sum() + target.sum() - intersection
    return ((intersection + smooth) / (union + smooth)).item()


def precision_recall(pred, target, threshold=0.5, smooth=1e-6):
    pb = (pred > threshold).float().view(-1)
    t  = target.float().view(-1)
    tp = (pb * t).sum()
    fp = (pb * (1 - t)).sum()
    fn = ((1 - pb) * t).sum()
    p  = ((tp + smooth) / (tp + fp + smooth)).item()
    r  = ((tp + smooth) / (tp + fn + smooth)).item()
    return p, r


# ============================================================
# EARLY STOPPING
# ============================================================
class EarlyStopping:
    """
    Para se val_loss não melhorar por `patience` épocas.
    patience=20 (era 15) — mais tempo para sair de platôs.
    """
    def __init__(self, patience=20, min_delta=1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float('inf')
        self.stop      = False

    def __call__(self, val_loss, model, checkpoint_path):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
            torch.save(model.state_dict(), checkpoint_path)
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
            return False


# ============================================================
# LOOPS
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for images, masks, _ in tqdm(loader, desc="  Treino", leave=False):
        images = images.to(device)
        masks  = masks.to(device)
        optimizer.zero_grad()
        preds = model(images)
        loss  = criterion(preds, masks)
        loss.backward()

        # ── MELHORIA: gradient clipping ─────────────────────
        # Evita gradientes muito grandes em épocas avançadas
        # Mantém o treino estável até a época 150
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = total_dice = total_iou  = 0.0
    total_prec = total_rec  = 0.0
    with torch.no_grad():
        for images, masks, _ in tqdm(loader, desc="  Val", leave=False):
            images = images.to(device)
            masks  = masks.to(device)
            preds  = model(images)
            total_loss += criterion(preds, masks).item()
            total_dice += dice_coefficient(preds, masks)
            total_iou  += iou_score(preds, masks)
            p, r        = precision_recall(preds, masks)
            total_prec += p
            total_rec  += r
    n = len(loader)
    return (total_loss / n, total_dice / n,
            total_iou  / n, total_prec / n, total_rec / n)


# ============================================================
# LOG
# ============================================================
def log(msg, log_file):
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


# ============================================================
# PLOT
# ============================================================
def plot_curves(history, stopped_epoch):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        f"Rodada 2+ — BCE+Dice + Aug original + melhorias "
        f"(parou época {stopped_epoch})",
        fontsize=12
    )

    axes[0].plot(history['train_loss'], label='Treino')
    axes[0].plot(history['val_loss'],   label='Validação')
    axes[0].set_title('Loss (BCE + Dice)')
    axes[0].set_xlabel('Época')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history['val_dice'], color='steelblue',
                 label='R2+ Dice')
    axes[1].axhline(0.8861, color='green', linestyle='--',
                    linewidth=1.5, label='R2 teste (0.886)')
    axes[1].axhline(0.8920, color='orange', linestyle=':',
                    linewidth=1.5, label='FARGO (0.892)')
    axes[1].set_title('Dice Score (Validação)')
    axes[1].set_xlabel('Época')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].plot(history['val_prec'], label='Precision',
                 color='blue')
    axes[2].plot(history['val_rec'],  label='Recall',
                 color='red')
    axes[2].axhline(0.8836, color='blue', linestyle='--',
                    linewidth=1, alpha=0.4, label='R2 Prec')
    axes[2].axhline(0.8905, color='red',  linestyle='--',
                    linewidth=1, alpha=0.4, label='R2 Rec')
    axes[2].set_title('Precision vs Recall')
    axes[2].set_xlabel('Época')
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(CURVE_FILE, dpi=150)
    plt.show()
    print(f"✅ Curvas salvas: {CURVE_FILE}")


# ============================================================
# MAIN
# ============================================================
def main():
    os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)

    header = f"""
{'='*60}
EXPERIMENTO — RODADA 2+
Data/Hora:  {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}
Dispositivo: {DEVICE}
─────────────────────────────────────────────────
IDÊNTICO À R2 (não alterado):
  Loss:        BCE + Dice Loss (50/50)
  Aug:         Rotation±30, HFlip, VFlip,
               Brightness/Contrast, GaussNoise,
               ElasticTransform
  Batch size:  {BATCH_SIZE}
  LR inicial:  {LR}

MELHORIAS vs R2:
  Épocas:      100 → {NUM_EPOCHS}
  ES patience: 15  → {EARLY_STOPPING}
  Scheduler:   patience=5 → 8
  Optimizer:   + weight_decay=1e-5
  Train loop:  + gradient clipping (max_norm=1.0)

BASELINE A SUPERAR (conjunto de TESTE):
  R2:    Dice=0.8861  IoU=0.7970
  FARGO: Dice=0.8920
{'='*60}
"""
    log(header, LOG_FILE)

    # DataLoaders — usa o mesmo aug da R2 (via get_dataloaders)
    train_loader, val_loader, _ = get_dataloaders(
        IMG_DIR, MASK_DIR, batch_size=BATCH_SIZE
    )

    # Modelo do zero — sem carregar checkpoint
    model     = UNet(in_channels=1, out_channels=1).to(DEVICE)
    criterion = BCEDiceLoss()

    # ── MELHORIA: weight_decay=1e-5 ────────────────────────
    # Regularização leve — ajuda a não overfitar nas épocas extras
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR, weight_decay=1e-5
    )

    # ── MELHORIA: scheduler patience=8 ─────────────────────
    # LR não cai tão rápido — modelo explora mais antes de convergir
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=8, factor=0.5
    )

    early_stopper = EarlyStopping(patience=EARLY_STOPPING)

    history = {
        'train_loss': [], 'val_loss': [],
        'val_dice':   [], 'val_iou':  [],
        'val_prec':   [], 'val_rec':  []
    }
    stopped_epoch = NUM_EPOCHS

    log("Iniciando treinamento...\n", LOG_FILE)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE
        )
        val_loss, val_dice, val_iou, val_prec, val_rec = validate(
            model, val_loader, criterion, DEVICE
        )
        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        history['val_iou'].append(val_iou)
        history['val_prec'].append(val_prec)
        history['val_rec'].append(val_rec)

        saved     = early_stopper(val_loss, model, CHECKPOINT)
        saved_str = "💾 salvo!" if saved \
                    else f"(sem melhora: {early_stopper.counter}/{EARLY_STOPPING})"

        # Indicador vs baseline R2 no teste
        delta     = val_dice - 0.8861
        delta_str = f"{'▲' if delta >= 0 else '▼'}{abs(delta):.4f}"

        # Gap P/R — quanto menor, melhor generalização esperada
        gap = abs(val_prec - val_rec)

        msg = (f"Época {epoch:3d}/{NUM_EPOCHS} | "
               f"Loss: {val_loss:.4f} | "
               f"Dice: {val_dice:.4f} ({delta_str}) | "
               f"IoU: {val_iou:.4f} | "
               f"P: {val_prec:.4f} R: {val_rec:.4f} "
               f"gap={gap:.3f} | {saved_str}")
        log(msg, LOG_FILE)

        if early_stopper.stop:
            stopped_epoch = epoch
            log(f"\n⛔ Early Stopping na época {epoch}!", LOG_FILE)
            break

    best_dice = max(history['val_dice'])
    best_iou  = max(history['val_iou'])

    summary = f"""
{'='*60}
RESULTADO FINAL — RODADA 2+
  Épocas executadas:  {stopped_epoch}
  Melhor Dice val:    {best_dice:.4f}
  Melhor IoU val:     {best_iou:.4f}
  Ganho Dice val:     {best_dice - 0.8861:+.4f} vs R2 teste
⚠️  Execute evaluate.py para o número oficial no TESTE
    Adicione: "Rodada2plus_BCE_Dice": {{"type": "unet",
               "checkpoint": "best_model_r2plus.pth"}}
{'='*60}
"""
    log(summary, LOG_FILE)
    plot_curves(history, stopped_epoch)


if __name__ == "__main__":
    main()