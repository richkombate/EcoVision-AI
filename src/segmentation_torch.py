"""Entraînement du modèle de segmentation sémantique PyTorch (U-Net léger / DeepLabV3).

* Entrée : image letterboxée ``seg_img_size`` (ratio conservé), normalisation ImageNet.
* Sortie : ``NUM_CLASSES + 1`` canaux (0 = fond, c+1 = classe c).
* Perte : entropie croisée pondérée (déséquilibre fond/déchets) + Dice multi-classes.
* Optimisation : AdamW + OneCycle, précision mixte (AMP) automatique sur GPU NVIDIA,
  early stopping sur la mIoU de validation. Meilleur checkpoint → ``models/seg_torch.pt``.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import CLASS_NAMES, NUM_CLASSES, Config
from .data_preparation import list_split_images
from .metrics import iou_from_confusion
from .preprocessing import SegAugmenter, letterbox, normalize
from .seg_models import build_seg_model, count_parameters
from .utils import bgr2rgb, get_device, get_logger, load_image, set_seed

log = get_logger()


def read_mask(path: Path) -> np.ndarray:
    m = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(f"Masque illisible : {path}")
    return m if m.ndim == 2 else m[..., 0]


def image_to_tensor(image_bgr: np.ndarray, img_size: int):
    """Prétraitement d'inférence : letterbox + normalisation → tenseur (1, 3, S, S)."""
    lb, meta = letterbox(image_bgr, img_size)
    x = normalize(bgr2rgb(lb)).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0), meta


class SegDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str, img_size: int, augment: bool = False):
        self.images = list_split_images(dataset_dir, split)
        self.mask_dir = Path(dataset_dir) / "masks" / split
        self.img_size = img_size
        self.aug = SegAugmenter() if augment else None

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        img = load_image(self.images[i])
        mask = read_mask(self.mask_dir / f"{self.images[i].stem}.png")
        if self.aug is not None:
            img, mask = self.aug(img, mask)
        img_lb, _ = letterbox(img, self.img_size)
        mask_lb, _ = letterbox(mask, self.img_size, pad_value=0, interpolation=cv2.INTER_NEAREST)
        x = normalize(bgr2rgb(img_lb)).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(mask_lb.astype(np.int64))


def _worker_init(_: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None and getattr(info.dataset, "aug", None) is not None:
        info.dataset.aug.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def class_weights_from_masks(mask_dir: Path, n_labels: int, max_files: int = 300) -> torch.Tensor:
    counts = np.zeros(n_labels, np.float64)
    for p in sorted(Path(mask_dir).glob("*.png"))[:max_files]:
        counts += np.bincount(read_mask(p).reshape(-1), minlength=n_labels)[:n_labels]
    freq = counts / max(counts.sum(), 1)
    w = 1.0 / np.sqrt(np.maximum(freq, 1e-4))
    w = np.clip(w / w.mean(), 0.2, 5.0)
    return torch.tensor(w, dtype=torch.float32)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    nc = logits.shape[1]
    probs = logits.float().softmax(1)
    onehot = F.one_hot(target, nc).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    card = probs.sum(dims) + onehot.sum(dims)
    return 1 - ((2 * inter + eps) / (card + eps))[1:].mean()


@torch.no_grad()
def evaluate_loader(model: torch.nn.Module, loader: DataLoader, device: str, n_labels: int,
                    ce_weight: torch.Tensor | None = None) -> dict[str, float]:
    model.eval()
    cm = torch.zeros(n_labels, n_labels, dtype=torch.long)
    losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(float(F.cross_entropy(logits, y, weight=ce_weight) + dice_loss(logits, y)))
        pred = logits.argmax(1)
        idx = (y * n_labels + pred).reshape(-1).cpu()
        cm += torch.bincount(idx, minlength=n_labels**2).reshape(n_labels, n_labels)
    cmn = cm.numpy()
    ious = iou_from_confusion(cmn)
    fg_cm = np.array([[cmn[0, 0], cmn[0, 1:].sum()], [cmn[1:, 0].sum(), cmn[1:, 1:].sum()]])
    return {"loss": float(np.mean(losses)) if losses else np.nan,
            "miou": float(np.nanmean(ious[1:])) if np.isfinite(ious[1:]).any() else 0.0,
            "fg_iou": float(iou_from_confusion(fg_cm)[1]) if np.isfinite(iou_from_confusion(fg_cm)[1]) else 0.0,
            "pixel_acc": float(np.diag(cmn).sum() / max(cmn.sum(), 1))}


def train_segmentation(cfg: Config, device: str = "auto", verbose: bool = True) -> dict[str, Any]:
    """Entraîne le modèle de segmentation sémantique et sauvegarde le meilleur checkpoint."""
    set_seed(cfg.seed)
    device = get_device(device)
    n_labels = NUM_CLASSES + 1
    ds_tr = SegDataset(cfg.dataset_dir, "train", cfg.seg_img_size, augment=True)
    ds_va = SegDataset(cfg.dataset_dir, "val", cfg.seg_img_size, augment=False)
    if len(ds_tr) == 0:
        raise RuntimeError("Jeu d'entraînement vide : lancez d'abord la préparation des données.")
    if len(ds_va) == 0:
        ds_va = SegDataset(cfg.dataset_dir, "train", cfg.seg_img_size, augment=False)
    bs = min(cfg.seg_batch, len(ds_tr))
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=cfg.seg_workers,
                       pin_memory=device == "cuda", drop_last=len(ds_tr) > bs, worker_init_fn=_worker_init)
    dl_va = DataLoader(ds_va, batch_size=bs, shuffle=False, num_workers=cfg.seg_workers)

    model = build_seg_model(cfg.seg_arch, n_labels, cfg.seg_base_channels, cfg.seg_pretrained_backbone).to(device)
    weights = class_weights_from_masks(cfg.dataset_dir / "masks" / "train", n_labels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.seg_lr, weight_decay=cfg.seg_weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.seg_lr, total_steps=max(1, cfg.seg_epochs * len(dl_tr)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    out_path = cfg.model_path("seg_torch")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Segmentation %s : %d paramètres, %d img train / %d val, device=%s",
             cfg.seg_arch, count_parameters(model), len(ds_tr), len(ds_va), device)

    history, best, bad_epochs = [], -1.0, 0
    t_start = time.time()
    for epoch in range(1, cfg.seg_epochs + 1):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y, weight=weights) + dice_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.detach().item() * len(x)
            n += len(x)
        val = evaluate_loader(model, dl_va, device, n_labels, weights)
        row = {"epoch": epoch, "train_loss": run_loss / max(n, 1), "val_loss": val["loss"],
               "val_miou": val["miou"], "val_fg_iou": val["fg_iou"], "val_pixel_acc": val["pixel_acc"],
               "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)
        if verbose:
            print(f"[Seg {cfg.seg_arch}] epoch {epoch:3d}/{cfg.seg_epochs} | train {row['train_loss']:.4f} "
                  f"| val {row['val_loss']:.4f} | mIoU {row['val_miou']:.3f} | fgIoU {row['val_fg_iou']:.3f}")
        score = val["miou"]
        if score > best:
            best, bad_epochs = score, 0
            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arch": cfg.seg_arch, "num_classes": n_labels, "base_channels": cfg.seg_base_channels,
                "img_size": cfg.seg_img_size, "class_names": CLASS_NAMES, "epoch": epoch,
                "val_miou": float(val["miou"]), "val_fg_iou": float(val["fg_iou"]),
                "trained_on": device, "date": datetime.now().isoformat(timespec="seconds"),
            }, out_path)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.seg_patience:
                log.info("Early stopping à l'epoch %d", epoch)
                break
    hist = pd.DataFrame(history)
    cfg.metrics_dir.mkdir(parents=True, exist_ok=True)
    hist.to_csv(cfg.metrics_dir / "seg_torch_history.csv", index=False)
    return {"weights": out_path, "history": hist, "best_val_miou": best, "device": device,
            "train_seconds": time.time() - t_start}


def load_seg_checkpoint(path: str | Path, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Charge un checkpoint de segmentation (par défaut sur CPU, pour l'inférence)."""
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    model = build_seg_model(ckpt["arch"], ckpt["num_classes"], ckpt.get("base_channels", 16), False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
