import marimo

__generated_with = "0.20.1"
app = marimo.App(width="full")


@app.cell
def _():
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"

    import csv
    import random
    from datetime import datetime
    import json
    import gc
    from sklearn.model_selection import KFold
    import pandas as pd

    import glob
    import matplotlib.pyplot as plt

    import numpy as np
    from PIL import Image

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, Subset
    from tqdm.autonotebook import tqdm

    import torchvision.transforms as T
    import segmentation_models_pytorch as smp


    MODEL_ID = "HybridResnetViT"
    csv_logger_path = f"{MODEL_ID.lower()}.csv"

    print(f"Saving to {csv_logger_path}")

    import wandb

    return (
        DataLoader,
        Dataset,
        F,
        Image,
        KFold,
        MODEL_ID,
        Subset,
        T,
        gc,
        json,
        nn,
        np,
        os,
        pd,
        random,
        smp,
        torch,
        tqdm,
        wandb,
    )


@app.cell
def _(gc, json, os, pd, torch, wandb):
    def save_wandb_table_to_csv(table: wandb.Table, path: str) -> str:
        """
        Convert a wandb.Table to a CSV file and return the saved path.
        """
        # table.data is a list of rows, table.columns is a list of column names
        df = pd.DataFrame(data=table.data, columns=table.columns)
        df.to_csv(path, index=False)
        return path

    class JSONRunLogger:
        """
        Logs everything for a single run into one JSON file:
          {
            "run_id": ...,
            "hparams": {...},
            "epochs": [
              {"epoch": 1, "split": "train", "metrics": {...}},
              {"epoch": 1, "split": "val",   "metrics": {...}},
              ...
              {"epoch": N+1, "split": "test", "metrics": {...}}
            ]
          }
        """

        def __init__(self, run_id: str, out_dir: str = "runs"):
            self.run_id = run_id
            self.out_dir = out_dir
            os.makedirs(out_dir, exist_ok=True)
            self.data = {
                "run_id": run_id,
                "hparams": {},
                "epochs": [],
            }
            self.json_path = os.path.join(out_dir, f"{run_id}.json")

        def set_hparams(self, hparams: dict):
            self.data["hparams"] = hparams

        def log_epoch(self, epoch: int, split: str, metrics: dict):
            self.data["epochs"].append(
                {
                    "epoch": epoch,
                    "split": split,  # "train" | "val" | "test"
                    "metrics": metrics,
                }
            )

        def save(self):
            with open(self.json_path, "w") as f:
                json.dump(self.data, f, indent=2)
            return self.json_path


    def cleanup_run(model):
        # Delete model and empty caches
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


    def save_model_checkpoint(
        model, optimizer, run_id, epoch, best_metric, out_dir="checkpoints"
    ):
        os.makedirs(out_dir, exist_ok=True)
        ckpt_path = os.path.join(out_dir, f"{run_id}.pth")

        checkpoint = {
            "run_id": run_id,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_metric": best_metric,  # e.g., best val Dice or IoU
        }
        torch.save(checkpoint, ckpt_path)
        return ckpt_path

    return (
        JSONRunLogger,
        cleanup_run,
        save_model_checkpoint,
        save_wandb_table_to_csv,
    )


@app.cell
def _(Dataset, Image, KFold, T, np, os, random, torch):
    # Reproducibility utilities
    def set_global_seed(seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False




    def subsample_indices(indices, fraction, seed=42):
        if fraction >= 1.0:
            return list(indices)
        rng = np.random.RandomState(seed)
        n = len(indices)
        k = max(1, int(n * fraction))
        sub_idx = list(indices)
        rng.shuffle(sub_idx)
        return sub_idx[:k]

    def kfold_splits(n_items, data_fraction, k_folds=5, val_frac=0.2, seed=42):
        """K-fold over the whole dataset. Fold f is the test set; the rest is the
        train/val pool, subsampled to data_fraction and split into train and val.

        Yields (fold, train_idx, val_idx, test_idx). Every item lands in exactly
        one test fold, so the union of the k test sets is the full dataset.
        """
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
        for f, (pool_rel, test_rel) in enumerate(kf.split(range(n_items)), start=1):
            pool = subsample_indices(list(pool_rel), data_fraction, seed=seed + f)
            rng = np.random.RandomState(seed + f)
            pool = list(pool)
            rng.shuffle(pool)
            n_val = max(1, int(round(len(pool) * val_frac)))
            yield f, pool[n_val:], pool[:n_val], list(test_rel)


    # Dataset
    class DrSAMVesselDataset(Dataset):
        def __init__(self, images_dir, masks_dir, image_size=(512, 512)):
            self.images_dir = images_dir
            self.masks_dir = masks_dir
            self.image_size = image_size

            # Collect base ids from images_dir
            self.image_files = sorted(
                [
                    f
                    for f in os.listdir(images_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))
                ]
            )
            if len(self.image_files) == 0:
                raise RuntimeError(f"No images found in {images_dir}")

            # Build simple transform: resize, convert to tensor, normalize
            # Typical for U-Net in medical imaging: resize to 256–512 and normalize to [0,1]. (Ronnbeger et al. 2015; common open-source U-Net codebases.)
            self.img_transform = T.Compose(
                [
                    T.Resize(image_size),
                    T.ToTensor(),
                    # For X-ray, often single-channel; we keep 3 channels if present and just scale to [0,1].
                ]
            )
            self.mask_transform = T.Compose(
                [
                    T.Resize(image_size, interpolation=T.InterpolationMode.NEAREST),
                    T.ToTensor(),  # will give in [0,1] if mask is 0/255
                ]
            )

        def __len__(self):
            return len(self.image_files)

        def _find_mask_path(self, img_name):
            base = os.path.splitext(img_name)[0]
            # Try common mask extensions
            for ext in [".png", ".jpg", ".jpeg", ".tif"]:
                candidate = os.path.join(self.masks_dir, base + ext)
                if os.path.exists(candidate):
                    return candidate
            raise FileNotFoundError(f"No mask found for image {img_name}")

        def __getitem__(self, idx):
            img_name = self.image_files[idx]
            img_path = os.path.join(self.images_dir, img_name)
            mask_path = self._find_mask_path(img_name)

            img = Image.open(img_path).convert(
                "L"
            )  # X-ray; convert to single channel
            img = img.convert(
                "RGB"
            )  # U-Net here expects 3 channels; you can use 1 if you prefer
            mask = Image.open(mask_path).convert("L")

            img = self.img_transform(img)
            mask = self.mask_transform(mask)

            # Binarize mask
            mask = (mask > 0.5).float()

            # FLIP THE MASK
            mask = 1.0 - mask

            return img, mask

    return DrSAMVesselDataset, kfold_splits, set_global_seed


@app.cell
def _(torch):
    def dice_coef(pred, target, eps=1e-6):
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
        target = (target > 0.5).float()
        intersection = (pred * target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = (2.0 * intersection + eps) / (union + eps)
        return dice.mean().item()


    def iou_coef(pred, target, eps=1e-6):
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
        target = (target > 0.5).float()
        intersection = (pred * target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
        iou = (intersection + eps) / (union + eps)
        return iou.mean().item()

    return


@app.cell
def _(np, torch):
    def train_one_epoch(model, loader, optimizer, device, criterion):
        model.train()
        running_loss = 0.0
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

        return running_loss / len(loader.dataset)


    def eval_one_epoch(model, loader, device, criterion):
        model.eval()
        losses = []
        dices = []
        ious = []

        with torch.no_grad():
            for imgs, masks in loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                B = imgs.size(0)

                logits = model(imgs)

                # per-image loss
                batch_losses = []
                for i in range(B):
                    sample_loss = criterion(
                        logits[i : i + 1],
                        masks[i : i + 1],
                    )
                    batch_losses.append(float(sample_loss.item()))
                batch_losses = np.array(batch_losses, dtype=np.float32)

                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                targets = masks.float()

                # per-image dice
                intersection = (preds * targets).sum(dim=(1, 2, 3))
                union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
                dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

                # per-image IoU
                i_inter = (preds * targets).sum(dim=(1, 2, 3))
                i_union = (
                    preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - i_inter
                )
                iou = (i_inter + 1e-6) / (i_union + 1e-6)

                losses.append(batch_losses)
                dices.append(dice.detach().cpu().numpy())
                ious.append(iou.detach().cpu().numpy())

        all_losses = (
            np.concatenate(losses) if losses else np.array([], dtype=np.float32)
        )
        all_dices = (
            np.concatenate(dices) if dices else np.array([], dtype=np.float32)
        )
        all_ious = np.concatenate(ious) if ious else np.array([], dtype=np.float32)

        return all_losses, all_dices, all_ious

    return eval_one_epoch, train_one_epoch


@app.cell
def _(F, nn, smp, torch):
    class DualBranchUNetDPT(nn.Module):
        def __init__(
            self,
            resnet_encoder: str = "resnet50",
            vit_encoder: str = "tu-vit_base_patch16_224",
            in_channels: int = 3,
            num_classes: int = 1,
            resnet_weights: str | None = "imagenet",
            vit_weights: str | None = None,
        ):
            super().__init__()

            # CNN branch
            self.unet_resnet = smp.Unet(
                encoder_name=resnet_encoder,
                encoder_weights=resnet_weights,
                in_channels=in_channels,
                classes=num_classes,
            )

            # ViT branch
            self.dpt_vit = smp.DPT(
                encoder_name=vit_encoder,
                encoder_weights=vit_weights,
                in_channels=in_channels,
                classes=num_classes,
            )

            # Fusion head: concat logits from both branches -> 1x1 conv
            self.fuse = nn.Conv2d(2 * num_classes, num_classes, kernel_size=1)

        def forward(self, x):
            logit_res = self.unet_resnet(x)  # [B, C, H, W] (already upsampled)
            logit_vit = self.dpt_vit(x)  # [B, C, H', W']

            # Align spatial sizes if needed
            if logit_res.shape[-2:] != logit_vit.shape[-2:]:
                logit_vit = F.interpolate(
                    logit_vit,
                    size=logit_res.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            fused = torch.cat([logit_res, logit_vit], dim=1)
            out = self.fuse(fused)
            return out

    return (DualBranchUNetDPT,)


@app.cell
def _(nn, torch):
    class DiceBCELoss(nn.Module):
        def __init__(self, smooth=1.0, dice_weight=0.5, bce_weight=0.5):
            super(DiceBCELoss, self).__init__()
            self.smooth = smooth
            self.dice_weight = dice_weight
            self.bce_weight = bce_weight
            self.bce = nn.BCEWithLogitsLoss()  # assumes logits as input

        def forward(self, logits, targets):
            """
            logits: (N, 1, H, W) or (N, H, W) unnormalized scores
            targets: same shape as logits, values in {0,1}
            """
            # Make shapes consistent
            if logits.ndim == 4 and logits.size(1) == 1:
                logits = logits.squeeze(1)
            if targets.ndim == 4 and targets.size(1) == 1:
                targets = targets.squeeze(1)

            # BCE loss (computed on logits directly)
            bce_loss = self.bce(logits, targets.float())

            # Dice loss (computed on probabilities)
            probs = torch.sigmoid(logits)
            probs_flat = probs.view(probs.size(0), -1)
            targets_flat = targets.view(targets.size(0), -1).float()

            intersection = (probs_flat * targets_flat).sum(dim=1)
            dice_score = (2.0 * intersection + self.smooth) / (
                probs_flat.sum(dim=1) + targets_flat.sum(dim=1) + self.smooth
            )
            dice_loss = 1.0 - dice_score.mean()

            # Combined loss
            loss = self.dice_weight * dice_loss + self.bce_weight * bce_loss
            return loss

    return (DiceBCELoss,)


@app.cell
def _(
    DataLoader,
    DiceBCELoss,
    DrSAMVesselDataset,
    DualBranchUNetDPT,
    JSONRunLogger,
    MODEL_ID,
    Subset,
    cleanup_run,
    eval_one_epoch,
    kfold_splits,
    os,
    save_model_checkpoint,
    save_wandb_table_to_csv,
    set_global_seed,
    torch,
    tqdm,
    train_one_epoch,
    wandb,
):
    def run_experiment(
        images_dir,
        masks_dir,
        data_fraction=1.0,
        k_folds=5,
        val_frac=0.2,         # add
        run_id_prefix=None,
        seed=42,
        image_size=(512, 512),
        batch_size=4,
        num_epochs=50,
        lr=1e-3,
        weight_decay=1e-5,
        num_workers=4,
        device=None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        set_global_seed(seed)

        # 1) Load full dataset and hold out a test set once (no separate val_frac)
        full_dataset = DrSAMVesselDataset(
            images_dir, masks_dir, image_size=image_size
        )
        fold_results = []

        for fold, train_idx, val_idx, test_indices in kfold_splits(
                len(full_dataset),
                data_fraction,
                k_folds=k_folds,
                val_frac=val_frac,
                seed=seed,
            ):
            train_set = Subset(full_dataset, train_idx)
            val_set = Subset(full_dataset, val_idx)
            test_set_fold = Subset(full_dataset, test_indices)

            train_loader = DataLoader(
                train_set,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True,
            )
            val_loader = DataLoader(
                val_set,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )
            test_loader = DataLoader(
                test_set_fold,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )

            # MODEL (your DualBranchUNetDPT)
            model = DualBranchUNetDPT(
                resnet_encoder="resnet50",
                vit_encoder="tu-vit_base_patch16_384",
                in_channels=3,
                num_classes=1,
                resnet_weights=None,
                vit_weights=None,
            ).to(device)

            criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=lr, weight_decay=weight_decay
            )

            # Run id per fold
            base_run_id = (
                run_id_prefix
                or f"{MODEL_ID.lower()}_frac{data_fraction}_seed{seed}"
            )
            fold_run_id = f"{base_run_id}_fold{fold}"

            # Hyperparameters / metadata
            hparams = {
                "model": MODEL_ID.lower(),
                "flipped_mask": True,
                "in_channels": 3,
                "out_channels": 1,
                "image_size": f"{image_size[0]}x{image_size[1]}",
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "optimizer": "Adam",
                "loss": "BCEWithLogitsLoss + Dice",
                "seed": seed,
                "data_fraction": data_fraction,
                "k_folds": k_folds,
                "fold": fold,
                "train_size": len(train_set),
                "val_size": len(val_set),
                "test_size": len(test_set_fold),
                "test_indices": [int(i) for i in test_indices],
                "device": device,
            }

            logger = JSONRunLogger(run_id=fold_run_id, out_dir="runs")
            logger.set_hparams(hparams)

            wandb_run = wandb.init(
                entity="i-chai5",
                project="PaperOne",
                name=fold_run_id,
                config=hparams,
                group=f"frac_{data_fraction}_kfold",
                tags=[
                    MODEL_ID,
                    f"frac={data_fraction}",
                    f"seed={seed}",
                    f"fold={fold}",
                ],
                reinit=True,
            )

            # Progress bar per fold
            epoch_bar = tqdm(
                range(1, num_epochs + 1),
                desc=(
                    f"{fold_run_id} ("
                    f"Train={len(train_set)}, Val={len(val_set)}, Test={len(test_set_fold)})"
                ),
                unit="epoch",
            )

            # Training loop
            for epoch in epoch_bar:
                train_loss = train_one_epoch(
                    model, train_loader, optimizer, device, criterion
                )
                val_loss, val_dice, val_iou = eval_one_epoch(
                    model, val_loader, device, criterion
                )

                epoch_bar.set_postfix(
                    {
                        "train_loss": f"{train_loss:.4f}",
                        "val_loss": f"{val_loss.mean():.4f}",
                        "val_dice": f"{val_dice.mean():.4f}",
                        "val_iou": f"{val_iou.mean():.4f}",
                    }
                )

                logger.log_epoch(
                    epoch=epoch,
                    split="train",
                    metrics={"loss": float(train_loss)},
                )
                logger.log_epoch(
                    epoch=epoch,
                    split="val",
                    metrics={
                        "loss": float(val_loss.mean()),
                        "dice": float(val_dice.mean()),
                        "iou": float(val_iou.mean()),
                    },
                )
                wandb.log(
                    {
                        "epoch": epoch,
                        "train/loss": float(train_loss),
                        "val/loss": float(val_loss.mean()),
                        "val/dice": float(val_dice.mean()),
                        "val/iou": float(val_iou.mean()),
                        "data_fraction": float(data_fraction),

                        "fold": fold,
                    },
                    step=epoch,
                )

            # Final test evaluation for this fold (per-image metrics)
            test_losses, test_dices, test_ious = eval_one_epoch(
                model,
                test_loader,
                device,
                criterion,
            )

            per_image_metrics = []
            test_table = wandb.Table(columns=["image_index", "loss", "dice", "iou"])

            for i, (loss_i, dice_i, iou_i) in enumerate(
                zip(test_losses, test_dices, test_ious)
            ):
                row = {
                    "image_index": int(test_indices[i]),
                    "loss": float(loss_i),
                    "dice": float(dice_i),
                    "iou": float(iou_i),
                }
                per_image_metrics.append(row)

                test_table.add_data(
                    row["image_index"],
                    row["loss"],
                    row["dice"],
                    row["iou"],
                )

                print(
                    f"[{fold_run_id}] TEST image {i:04d}: "
                    f"Loss={row['loss']:.4f} "
                    f"Dice={row['dice']:.4f} "
                    f"IoU={row['iou']:.4f}"
                )

            logger.log_epoch(
                epoch=num_epochs + 1,
                split="test",
                metrics={
                    "per_image": per_image_metrics,
                    "loss_mean": float(test_losses.mean()),
                    "dice_mean": float(test_dices.mean()),
                    "iou_mean": float(test_ious.mean()),
                },
            )

            wandb.log(
                {
                    "test/per_image_metrics": test_table,
                    "test/loss_mean": float(test_losses.mean()),
                    "test/dice_mean": float(test_dices.mean()),
                    "test/iou_mean": float(test_ious.mean()),

                    "fold": fold,
                }
            )

            csv_path = os.path.join(
                "/paper1/test_csvs",
                f"{fold_run_id}_test_per_image_metrics.csv",
            )
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            save_wandb_table_to_csv(test_table, csv_path)

            json_path = logger.save()
            ckpt_path = save_model_checkpoint(
                model=model,
                optimizer=optimizer,
                run_id=fold_run_id,
                epoch=num_epochs,
                best_metric=test_dices.mean(),  # or best val if you track it
                out_dir="/paper1/HybridResnet_ViT/models",
            )

            wandb.save(json_path)
            wandb_run.finish()
            cleanup_run(model)

            fold_results.append(
                {

                    "fold": fold,
                    "test_loss": float(test_losses.mean()),
                    "test_dice": float(test_dices.mean()),
                    "test_iou": float(test_ious.mean()),
                    "log_path": json_path,
                    "checkpoint_path": ckpt_path,
                }
            )

        # Aggregate across folds (same pattern as diffusion version)
        n_runs = len(fold_results)
        avg_test_loss = sum(fr["test_loss"] for fr in fold_results) / n_runs
        avg_test_dice = sum(fr["test_dice"] for fr in fold_results) / n_runs
        avg_test_iou = sum(fr["test_iou"] for fr in fold_results) / n_runs

        return {
            "fold_results": fold_results,
            "avg_test_loss": avg_test_loss,
            "avg_test_dice": avg_test_dice,
            "avg_test_iou": avg_test_iou,
        }

    return (run_experiment,)


@app.cell
def _(os, run_experiment):
    # You can parametrize these via argparse if desired.
    DATA_ROOT = "/paper1/benchmarkDataset/"
    IMAGES_DIR = os.path.join(DATA_ROOT, "images")
    MASKS_DIR = os.path.join(DATA_ROOT, "masks")

    # Typical experiment: run with multiple fractions to study data efficiency
    fractions = [0.05, 0.1, 0.25]

    seeds = [1,2,3,4,5]
    for seed in seeds:
        for frac in fractions:
            run_experiment(
                images_dir=IMAGES_DIR,
                masks_dir=MASKS_DIR,
                data_fraction=frac,
                k_folds=5,
                val_frac=0.2,         # add
                seed=seed,  # keep same seed so test split and fold assignment stay reproducible
                image_size=(384, 384),
                batch_size=16,
                num_epochs=50,
                lr=1e-4,
                weight_decay=1e-5,
                num_workers=0,
            )
    return


if __name__ == "__main__":
    app.run()
