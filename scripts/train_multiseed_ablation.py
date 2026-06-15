from pathlib import Path
import os
import csv
import json
import random
import argparse
from datetime import datetime

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

import albumentations as A

from models.unet import UNet


# ============================================================
# DATASET
# ============================================================

class OCTADataset(Dataset):
    def __init__(self, subject_ids, img_dir, mask_dir, transform=None):
        self.subject_ids = subject_ids
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform

    def __len__(self):
        return len(self.subject_ids)

    def __getitem__(self, idx):
        subject_id = self.subject_ids[idx]

        img_path = os.path.join(self.img_dir, f"{subject_id}.bmp")
        mask_path = os.path.join(self.mask_dir, f"{subject_id}.bmp")

        image = np.array(Image.open(img_path).convert("L"), dtype=np.float32) / 255.0

        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        mask = (mask > 127).astype(np.float32)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        image = torch.from_numpy(image).unsqueeze(0).float()
        mask = torch.from_numpy(mask).unsqueeze(0).float()

        return image, mask, subject_id


# ============================================================
# AUGMENTATION POLICIES
# ============================================================

def get_train_transform(policy):
    if policy == "none":
        return None

    if policy == "geometric":
        return A.Compose([
            A.Rotate(limit=30, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
        ])

    if policy == "intensity":
        return A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.4
            ),
            A.GaussNoise(p=0.2),
        ])

    if policy == "geometric_intensity":
        return A.Compose([
            A.Rotate(limit=30, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.4
            ),
            A.GaussNoise(p=0.2),
        ])

    if policy == "full":
        return A.Compose([
            A.Rotate(limit=30, p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.4
            ),
            A.GaussNoise(p=0.2),
            A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        ])

    raise ValueError(f"Unknown augmentation policy: {policy}")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATALOADERS
# ============================================================

def get_dataloaders(img_dir, mask_dir, batch_size, seed, policy):
    all_ids = sorted([
        f.replace(".bmp", "")
        for f in os.listdir(img_dir)
        if f.endswith(".bmp")
    ])

    train_ids, temp_ids = train_test_split(
        all_ids,
        test_size=0.30,
        random_state=seed
    )

    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        random_state=seed
    )

    train_transform = get_train_transform(policy)

    train_ds = OCTADataset(train_ids, img_dir, mask_dir, transform=train_transform)
    val_ds = OCTADataset(val_ids, img_dir, mask_dir, transform=None)
    test_ds = OCTADataset(test_ids, img_dir, mask_dir, transform=None)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_ids, val_ids, test_ids


# ============================================================
# LOSS
# ============================================================

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )

        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()

    def forward(self, pred, target):
        return self.bce(pred, target) + self.dice(pred, target)


# ============================================================
# METRICS
# ============================================================

def compute_metrics(pred, target, threshold=0.5, smooth=1e-6):
    pred_bin = (pred > threshold).float()
    target = target.float()

    pred_flat = pred_bin.view(-1)
    target_flat = target.view(-1)

    tp = (pred_flat * target_flat).sum()
    fp = (pred_flat * (1 - target_flat)).sum()
    fn = ((1 - pred_flat) * target_flat).sum()

    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)

    return {
        "dice": dice.item(),
        "iou": iou.item(),
        "precision": precision.item(),
        "recall": recall.item(),
    }


# ============================================================
# TRAIN / VALIDATION
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip):
    model.train()
    total_loss = 0.0

    for images, masks, _ in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        preds = model(images)

        loss = criterion(preds, masks)
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    metrics = {
        "dice": [],
        "iou": [],
        "precision": [],
        "recall": [],
    }

    with torch.no_grad():
        for images, masks, _ in tqdm(loader, desc="Val", leave=False):
            images = images.to(device)
            masks = masks.to(device)

            preds = model(images)
            loss = criterion(preds, masks)

            total_loss += loss.item()

            batch_metrics = compute_metrics(preds, masks)
            for key in metrics:
                metrics[key].append(batch_metrics[key])

    result = {
        "loss": total_loss / len(loader),
        "dice": float(np.mean(metrics["dice"])),
        "iou": float(np.mean(metrics["iou"])),
        "precision": float(np.mean(metrics["precision"])),
        "recall": float(np.mean(metrics["recall"])),
    }

    return result


def evaluate_test(model, loader, device):
    model.eval()

    rows = []

    with torch.no_grad():
        for images, masks, subject_ids in tqdm(loader, desc="Test", leave=False):
            images = images.to(device)
            masks = masks.to(device)

            preds = model(images)
            m = compute_metrics(preds, masks)

            rows.append({
                "subject_id": subject_ids[0],
                "dice": m["dice"],
                "iou": m["iou"],
                "precision": m["precision"],
                "recall": m["recall"],
            })

    summary = {
        "dice_mean": float(np.mean([r["dice"] for r in rows])),
        "dice_std": float(np.std([r["dice"] for r in rows], ddof=1)),
        "iou_mean": float(np.mean([r["iou"] for r in rows])),
        "iou_std": float(np.std([r["iou"] for r in rows], ddof=1)),
        "precision_mean": float(np.mean([r["precision"] for r in rows])),
        "precision_std": float(np.std([r["precision"] for r in rows], ddof=1)),
        "recall_mean": float(np.mean([r["recall"] for r in rows])),
        "recall_std": float(np.std([r["recall"] for r in rows], ddof=1)),
    }

    return summary, rows


# ============================================================
# EARLY STOPPING BY VALIDATION DICE
# ============================================================

class EarlyStoppingDice:
    def __init__(self, patience=20, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_dice = -float("inf")
        self.stop = False

    def __call__(self, val_dice, model, checkpoint_path):
        if val_dice > self.best_dice + self.min_delta:
            self.best_dice = val_dice
            self.counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            return True

        self.counter += 1

        if self.counter >= self.patience:
            self.stop = True

        return False


# ============================================================
# CSV HELPERS
# ============================================================

def append_csv(path, row, fieldnames):
    file_exists = os.path.exists(path)

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def save_subject_metrics(path, rows):
    fieldnames = ["subject_id", "dice", "iou", "precision", "recall"]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--project_root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--policy",
        type=str,
        required=True,
        choices=["none", "geometric", "intensity", "geometric_intensity", "full"]
    )

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_epochs", type=int, default=150)
    parser.add_argument("--early_patience", type=int, default=20)
    parser.add_argument("--scheduler_patience", type=int, default=8)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_dir = os.path.join(args.project_root, "data", "processed", "OCTA_6mm", "images")
    mask_dir = os.path.join(args.project_root, "data", "processed", "OCTA_6mm", "masks")

    results_dir = os.path.join(args.project_root, "results", "multiseed_ablation")
    os.makedirs(results_dir, exist_ok=True)

    run_name = f"unet_seed{args.seed}_{args.policy}"

    checkpoint_path = os.path.join(results_dir, f"{run_name}_best.pth")
    history_path = os.path.join(results_dir, f"{run_name}_history.json")
    split_path = os.path.join(results_dir, f"{run_name}_split.json")
    subject_metrics_path = os.path.join(results_dir, f"{run_name}_subject_metrics.csv")
    summary_csv_path = os.path.join(results_dir, "summary_results.csv")

    print("=" * 70)
    print(f"Run: {run_name}")
    print(f"Date: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Seed: {args.seed}")
    print(f"Augmentation policy: {args.policy}")
    print("=" * 70)

    train_loader, val_loader, test_loader, train_ids, val_ids, test_ids = get_dataloaders(
        img_dir=img_dir,
        mask_dir=mask_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        policy=args.policy,
    )

    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "policy": args.policy,
                "train_ids": train_ids,
                "val_ids": val_ids,
                "test_ids": test_ids,
            },
            f,
            indent=2
        )

    model = UNet(in_channels=1, out_channels=1).to(device)
    criterion = BCEDiceLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=args.scheduler_patience,
        factor=0.5
    )

    early_stopper = EarlyStoppingDice(
        patience=args.early_patience,
        min_delta=1e-4
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_dice": [],
        "val_iou": [],
        "val_precision": [],
        "val_recall": [],
        "lr": [],
    }

    stopped_epoch = args.num_epochs

    for epoch in range(1, args.num_epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_clip=args.grad_clip,
        )

        val = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step(val["dice"])

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_dice"].append(val["dice"])
        history["val_iou"].append(val["iou"])
        history["val_precision"].append(val["precision"])
        history["val_recall"].append(val["recall"])
        history["lr"].append(current_lr)

        saved = early_stopper(val["dice"], model, checkpoint_path)

        print(
            f"Epoch {epoch:03d}/{args.num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val['loss']:.4f} | "
            f"Dice: {val['dice']:.4f} | "
            f"IoU: {val['iou']:.4f} | "
            f"P: {val['precision']:.4f} | "
            f"R: {val['recall']:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"{'saved' if saved else f'no improve {early_stopper.counter}/{args.early_patience}'}"
        )

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if early_stopper.stop:
            stopped_epoch = epoch
            print(f"Early stopping at epoch {epoch}")
            break

    print("Loading best checkpoint for test evaluation...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    test_summary, subject_rows = evaluate_test(model, test_loader, device)
    save_subject_metrics(subject_metrics_path, subject_rows)

    summary_row = {
        "run_name": run_name,
        "seed": args.seed,
        "policy": args.policy,
        "stopped_epoch": stopped_epoch,
        "best_val_dice": max(history["val_dice"]),
        "best_val_iou": max(history["val_iou"]),
        "test_dice_mean": test_summary["dice_mean"],
        "test_dice_std": test_summary["dice_std"],
        "test_iou_mean": test_summary["iou_mean"],
        "test_iou_std": test_summary["iou_std"],
        "test_precision_mean": test_summary["precision_mean"],
        "test_precision_std": test_summary["precision_std"],
        "test_recall_mean": test_summary["recall_mean"],
        "test_recall_std": test_summary["recall_std"],
    }

    append_csv(
        summary_csv_path,
        summary_row,
        fieldnames=list(summary_row.keys())
    )

    print("=" * 70)
    print("TEST RESULTS")
    print(f"Dice:      {test_summary['dice_mean']:.4f} ± {test_summary['dice_std']:.4f}")
    print(f"IoU:       {test_summary['iou_mean']:.4f} ± {test_summary['iou_std']:.4f}")
    print(f"Precision: {test_summary['precision_mean']:.4f} ± {test_summary['precision_std']:.4f}")
    print(f"Recall:    {test_summary['recall_mean']:.4f} ± {test_summary['recall_std']:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()