# train_rodada1.py
# =============================================================
# REGISTRO PARA PAPER:
# Rodada 1 — Baseline U-Net 2D SEM augmentation
# Reproduzido em maio/2026 para documentar as curvas de treino
# da versão preliminar do paper.
#
# CONFIGURAÇÃO (idêntica à R2 exceto onde anotado):
#   - Loss:              BCE + Dice (50/50)
#   - Augmentation:      DESLIGADA  (transform=None em todos os splits)
#   - Batch size:        4
#   - LR:                1e-4
#   - NUM_EPOCHS:        100         (vs 150 na R2+)
#   - EARLY_STOPPING:    15          (vs 20 na R2+)
#   - Scheduler:         ReduceLROnPlateau, patience=5  (vs 8 na R2+)
#   - Optimizer:         Adam (sem weight_decay)
#   - Train loop:        sem gradient clipping
#   - Seed:              42  (mesmo split da R2 / R2+ / R3 / R4)
#
# RESULTADO DE TESTE ESPERADO (paper preliminar):
#   Dice=0.869  IoU=0.770  Precision=0.883  Recall=0.857
#
# OBSERVAÇÃO:
# Este script é auto-contido — não modifica utils/dataset.py.
# Ele importa apenas a classe OCTADataset e monta os DataLoaders
# localmente com transform=None, garantindo que R1 é puramente o
# baseline sem augmentation.
# =============================================================

from pathlib import Path
import os
import json
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from models.unet import UNet
from utils.dataset import OCTADataset


# ============================================================
# CONFIGURAÇÕES
# ============================================================
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
IMG_DIR        = os.path.join(PROJECT_ROOT, "data", "processed", "OCTA_6mm", "images")
MASK_DIR       = os.path.join(PROJECT_ROOT, "data", "processed", "OCTA_6mm", "masks")

BATCH_SIZE     = 4
LR             = 1e-4
NUM_EPOCHS     = 100
EARLY_STOPPING = 15
SEED           = 42
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT     = os.path.join(PROJECT_ROOT, "results", "best_model_rod1.pth")
LOG_FILE       = os.path.join(PROJECT_ROOT, "results", "training_log_rod1.txt")
HISTORY_FILE   = os.path.join(PROJECT_ROOT, "results", "history_rod1.json")
CURVE_FILE     = os.path.join(PROJECT_ROOT, "results", "training_curves_rod1.png")


# ============================================================
# LOSS FUNCTIONS — idênticas à R2/R2+
# ============================================================
class DiceLoss(nn.Module):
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
    def __init__(self):
        super().__init__()
        self.bce  = nn.BCELoss()
        self.dice = DiceLoss()

    def forward(self, pred, target):
        return self.bce(pred, target) + self.dice(pred, target)


# ============================================================
# MÉTRICAS — idênticas ao train.py original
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
# EARLY STOPPING — patience=15 (R1 baseline)
# ============================================================
class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-4):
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
# DATALOADERS SEM AUGMENTATION
# ============================================================
def get_dataloaders_no_aug(img_dir, mask_dir, batch_size=4, seed=42):
    """
    Versão local de get_dataloaders SEM augmentation.

    Replica EXATAMENTE o split de utils.dataset.get_dataloaders
    (70/15/15 com seed=42), garantindo o mesmo conjunto de sujeitos
    em treino, validação e teste das demais rodadas.

    A diferença é que aqui TODOS os splits usam transform=None.
    """
    all_ids = sorted([
        f.replace('.bmp', '')
        for f in os.listdir(img_dir)
        if f.endswith('.bmp')
    ])
    print(f"Total de sujeitos: {len(all_ids)}")

    train_ids, temp_ids = train_test_split(all_ids, test_size=0.30, random_state=seed)
    val_ids,   test_ids = train_test_split(temp_ids, test_size=0.50, random_state=seed)

    print(f"  Treino:    {len(train_ids)} sujeitos  (SEM augmentation)")
    print(f"  Validação: {len(val_ids)} sujeitos")
    print(f"  Teste:     {len(test_ids)} sujeitos")

    # transform=None em TODOS os splits — R1 não usa augmentation
    train_ds = OCTADataset(train_ids, img_dir, mask_dir, transform=None)
    val_ds   = OCTADataset(val_ids,   img_dir, mask_dir, transform=None)
    test_ds  = OCTADataset(test_ids,  img_dir, mask_dir, transform=None)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


# ============================================================
# LOOPS — sem gradient clipping (R1 baseline)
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
        optimizer.step()                       # <-- sem gradient clipping
        total_loss += loss.item()
    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = total_dice = total_iou = 0.0
    total_prec = total_rec = 0.0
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
# PLOT — compara contra a LITERATURA (não vs R2)
# ============================================================
def plot_curves(history, stopped_epoch):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        f"Rodada 1 — Baseline U-Net 2D sem augmentation "
        f"(parou época {stopped_epoch})",
        fontsize=12
    )

    axes[0].plot(history['train_loss'], label='Treino')
    axes[0].plot(history['val_loss'],   label='Validação')
    axes[0].set_title('Loss (BCE + Dice)')
    axes[0].set_xlabel('Época')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history['val_dice'], color='steelblue', label='R1 Dice')
    axes[1].axhline(0.891, color='green',  linestyle='--', linewidth=1.5,
                    label='U-Net ref. (0.891)')
    axes[1].axhline(0.882, color='orange', linestyle=':',  linewidth=1.5,
                    label='IPN (0.882)')
    axes[1].set_title('Dice Score (Validação)')
    axes[1].set_xlabel('Época')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].plot(history['val_prec'], label='Precision', color='blue')
    axes[2].plot(history['val_rec'],  label='Recall',    color='red')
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

    # ── REPRODUTIBILIDADE ────────────────────────────────────
    # Fixa todas as fontes de aleatoriedade que conseguimos controlar.
    # CUDA ainda pode introduzir variações pequenas (~0,005 no Dice),
    # mas dois runs consecutivos ficam muito mais próximos com isto.
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    # ─────────────────────────────────────────────────────────

    header = f"""
{'='*60}
EXPERIMENTO — RODADA 1 (BASELINE SEM AUGMENTATION)
Data/Hora:  {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}
Dispositivo: {DEVICE}
─────────────────────────────────────────────────
CONFIGURAÇÃO:
  Loss:        BCE + Dice Loss (50/50)
  Aug:         DESLIGADA (transform=None)
  Batch size:  {BATCH_SIZE}
  LR inicial:  {LR}
  Épocas:      {NUM_EPOCHS}
  ES patience: {EARLY_STOPPING}
  Scheduler:   ReduceLROnPlateau, patience=5
  Optimizer:   Adam (sem weight_decay, sem gradient clipping)
  Seed:        {SEED}

RESULTADO DE TESTE ESPERADO (do paper preliminar):
  Dice=0.869  IoU=0.770  P=0.883  R=0.857
{'='*60}
"""
    log(header, LOG_FILE)

    # DataLoaders SEM augmentation
    train_loader, val_loader, _ = get_dataloaders_no_aug(
        IMG_DIR, MASK_DIR, batch_size=BATCH_SIZE, seed=SEED
    )

    # Modelo do zero
    model     = UNet(in_channels=1, out_channels=1).to(DEVICE)
    criterion = BCEDiceLoss()

    # Otimizador SEM weight_decay (R1 baseline)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Scheduler patience=5 (R1 baseline)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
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
        train_loss = train_one_epoch(model, train_loader, optimizer,
                                     criterion, DEVICE)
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
        saved_str = ("💾 salvo!" if saved
                     else f"(sem melhora: {early_stopper.counter}/{EARLY_STOPPING})")

        msg = (f"Época {epoch:3d}/{NUM_EPOCHS} | "
               f"Train Loss: {train_loss:.4f} | "
               f"Val Loss: {val_loss:.4f} | "
               f"Dice: {val_dice:.4f} | "
               f"IoU: {val_iou:.4f} | "
               f"P: {val_prec:.4f} R: {val_rec:.4f} | {saved_str}")
        log(msg, LOG_FILE)

        # Salva history a cada época — resiliência caso o treino caia
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)

        if early_stopper.stop:
            stopped_epoch = epoch
            log(f"\n⛔ Early Stopping na época {epoch}!", LOG_FILE)
            break

    best_dice = max(history['val_dice'])
    best_iou  = max(history['val_iou'])

    summary = f"""
{'='*60}
RESULTADO FINAL — RODADA 1 (BASELINE)
  Épocas executadas:  {stopped_epoch}
  Melhor Dice val:    {best_dice:.4f}
  Melhor IoU val:     {best_iou:.4f}
─────────────────────────────────────────────────
Próximos passos:
  1. Executar evaluate.py para a métrica oficial no TESTE
  2. Usar history_rod1.json para gerar a Figura 4 do paper:
        python fig_b_curvas_treino_r1.py history_rod1.json
{'='*60}
"""
    log(summary, LOG_FILE)
    plot_curves(history, stopped_epoch)


if __name__ == "__main__":
    main()
