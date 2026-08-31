import marimo

__generated_with = "0.20.1"
app = marimo.App(width="full")


@app.cell
def _():
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"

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


    MODEL_ID = "sam"
    csv_logger_path = f"{MODEL_ID.lower()}.csv"

    print(f"Saving to {csv_logger_path}")

    import wandb


    return (
        DataLoader,
        Dataset,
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
        torch,
        tqdm,
        wandb,
    )


@app.cell
def _(nn, np, torch):
    class PositivePointSampler:
        def __init__(
            self,
            prob_threshold=0.5,
            num_random_samples=100,
            selection_radius=15,
            exclude_radius=25,
            second_point_selection_radius=80,
            num_points_total=5,
        ):
            self.prob_threshold = prob_threshold
            self.num_random_samples = num_random_samples
            self.selection_radius = selection_radius
            self.exclude_radius = exclude_radius
            self.second_point_selection_radius = second_point_selection_radius
            self.num_points_total = num_points_total

        def _probability_map(self, image_rgb):
            gray = image_rgb.mean(axis=2)
            prob = 1.0 - (gray / 255.0)
            return prob

        def _sample_dense_point(self, ys, xs, radius):
            if len(xs) == 0:
                return None

            if len(xs) > self.num_random_samples:
                idx = np.random.choice(
                    len(xs), self.num_random_samples, replace=False
                )
                xs = xs[idx]
                ys = ys[idx]

            pts = np.stack([xs, ys], axis=1)
            best_i = 0
            best_count = -1
            for i in range(len(pts)):
                d2 = np.sum((pts - pts[i]) ** 2, axis=1)
                count = np.sum(d2 <= radius**2)
                if count > best_count:
                    best_count = count
                    best_i = i
            return tuple(pts[best_i])

        def _mask_out_disk(self, xs, ys, center, radius):
            cx, cy = center
            d2 = (xs - cx) ** 2 + (ys - cy) ** 2
            keep = d2 > radius**2
            return ys[keep], xs[keep]

        def initial_points(self, image_rgb):
            prob = self._probability_map(image_rgb)
            ys, xs = np.where(prob >= self.prob_threshold)

            p1 = self._sample_dense_point(ys, xs, self.selection_radius)
            if p1 is None:
                h, w = prob.shape
                return np.array([[w // 2, h // 2]], dtype=np.float32), np.array(
                    [1], dtype=np.int32
                )

            ys2, xs2 = self._mask_out_disk(xs, ys, p1, self.exclude_radius)
            if len(xs2) == 0:
                points = np.array([[p1[0], p1[1]]], dtype=np.float32)
                labels = np.array([1], dtype=np.int32)
                return points, labels

            p2 = self._sample_dense_point(
                ys2, xs2, self.second_point_selection_radius
            )
            if p2 is None:
                points = np.array([[p1[0], p1[1]]], dtype=np.float32)
                labels = np.array([1], dtype=np.int32)
                return points, labels

            points = np.array([[p1[0], p1[1]], [p2[0], p2[1]]], dtype=np.float32)
            labels = np.array([1, 1], dtype=np.int32)
            return points, labels

        def add_iterative_points(
            self, image_rgb, current_mask, existing_points, existing_labels
        ):
            prob = self._probability_map(image_rgb)
            candidate = (prob >= self.prob_threshold) & (~current_mask.astype(bool))
            ys, xs = np.where(candidate)

            if len(xs) == 0:
                return existing_points, existing_labels

            p = self._sample_dense_point(ys, xs, self.selection_radius)
            if p is None:
                return existing_points, existing_labels

            new_point = np.array([[p[0], p[1]]], dtype=np.float32)
            new_label = np.array([1], dtype=np.int32)
            points = np.concatenate([existing_points, new_point], axis=0)
            labels = np.concatenate([existing_labels, new_label], axis=0)

            if len(points) > self.num_points_total:
                points = points[: self.num_points_total]
                labels = labels[: self.num_points_total]

            return points, labels


    class DrSAMSegmenter(nn.Module):
        def __init__(
            self,
            sam_model_type="vit_b",
            sam_checkpoint=None,
            device="cuda",
            prob_threshold=0.5,
            num_random_samples=100,
            selection_radius=15,
            exclude_radius=25,
            second_point_selection_radius=80,
            num_points_total=5,
            iterative_rounds=3,
        ):
            super().__init__()

            from segment_anything import SamPredictor, sam_model_registry

            self.device = device
            sam = sam_model_registry[sam_model_type](checkpoint=sam_checkpoint)
            sam.to(device)
            self.predictor = SamPredictor(sam)
            self.point_sampler = PositivePointSampler(
                prob_threshold=prob_threshold,
                num_random_samples=num_random_samples,
                selection_radius=selection_radius,
                exclude_radius=exclude_radius,
                second_point_selection_radius=second_point_selection_radius,
                num_points_total=num_points_total,
            )
            self.iterative_rounds = iterative_rounds

        @torch.no_grad()
        def forward(self, imgs, batch_boxes):
            """
            imgs: Tensor [B, 3, H, W] in [0, 1]
            batch_boxes: list of length B, each element is a tensor [N_i, 4] in XYXY format
            returns: Tensor [B, 1, H, W]
            """
            batch_masks = []

            for img_tensor, boxes_tensor in zip(imgs, batch_boxes):
                img_np = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
                img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)

                self.predictor.set_image(img_np)

                h, w = img_np.shape[:2]
                combined_mask = np.zeros((h, w), dtype=np.uint8)

                boxes_np = boxes_tensor.detach().cpu().numpy()
                if boxes_np.ndim == 1:
                    boxes_np = boxes_np[None, :]

                for box_xyxy in boxes_np:
                    x1, y1, x2, y2 = box_xyxy.astype(np.float32)

                    crop_x1 = max(0, int(np.floor(x1)))
                    crop_y1 = max(0, int(np.floor(y1)))
                    crop_x2 = min(w, int(np.ceil(x2)))
                    crop_y2 = min(h, int(np.ceil(y2)))

                    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
                        continue

                    crop = img_np[crop_y1:crop_y2, crop_x1:crop_x2]
                    points, labels = self.point_sampler.initial_points(crop)

                    points[:, 0] += crop_x1
                    points[:, 1] += crop_y1

                    masks, scores, _ = self.predictor.predict(
                        point_coords=points,
                        point_labels=labels,
                        box=np.array([x1, y1, x2, y2], dtype=np.float32),
                        multimask_output=False,
                    )

                    best_mask = masks[0].astype(np.uint8)
                    combined_mask = np.maximum(combined_mask, best_mask)

                mask_tensor = torch.from_numpy(combined_mask).float().unsqueeze(0)
                batch_masks.append(mask_tensor)

            return torch.stack(batch_masks, dim=0).to(imgs.device)


    def drsam_collate_fn(batch):
        imgs, masks, boxes = zip(*batch)
        imgs = torch.stack(imgs, dim=0)
        masks = torch.stack(masks, dim=0)
        return imgs, masks, list(boxes)

    return DrSAMSegmenter, drsam_collate_fn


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
            "optimizer_state_dict": optimizer.state_dict()
            if optimizer is not None
            else None,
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
def _(Dataset, Image, KFold, T, json, np, os, random, torch):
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
        def __init__(
            self, images_dir, masks_dir, metadata_path, image_size=(512, 512)
        ):
            self.images_dir = images_dir
            self.masks_dir = masks_dir
            self.metadata_path = metadata_path
            self.image_size = image_size

            self.image_files = sorted(
                [
                    f
                    for f in os.listdir(images_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))
                ]
            )

            if len(self.image_files) == 0:
                raise RuntimeError(f"No images found in {images_dir}")

            with open(metadata_path, "r") as f:
                metadata = json.load(f)

            self.metadata_by_id = {}
            for item in metadata:
                image_id = str(item["image_id"])
                self.metadata_by_id[image_id] = item

            self.img_transform = T.Compose(
                [
                    T.Resize(image_size),
                    T.ToTensor(),
                ]
            )
            self.mask_transform = T.Compose(
                [
                    T.Resize(image_size, interpolation=T.InterpolationMode.NEAREST),
                    T.ToTensor(),
                ]
            )

        def __len__(self):
            return len(self.image_files)

        def _find_mask_path(self, img_name):
            base = os.path.splitext(img_name)[0]
            for ext in [".png", ".jpg", ".jpeg", ".tif"]:
                candidate = os.path.join(self.masks_dir, base + ext)
                if os.path.exists(candidate):
                    return candidate
            raise FileNotFoundError(f"No mask found for image {img_name}")

        def _resize_boxes(self, boxes, orig_w, orig_h, new_w, new_h):
            sx = new_w / orig_w
            sy = new_h / orig_h
            resized = []
            for x, y, w, h in boxes:
                x1 = x * sx
                y1 = y * sy
                x2 = (x + w) * sx
                y2 = (y + h) * sy
                resized.append([x1, y1, x2, y2])
            return np.array(resized, dtype=np.float32)

        def __getitem__(self, idx):
            img_name = self.image_files[idx]
            img_path = os.path.join(self.images_dir, img_name)
            mask_path = self._find_mask_path(img_name)

            img_pil = Image.open(img_path).convert("L").convert("RGB")
            mask_pil = Image.open(mask_path).convert("L")

            orig_w, orig_h = img_pil.size
            new_h, new_w = self.image_size

            base = os.path.splitext(img_name)[0]
            meta = self.metadata_by_id.get(str(int(base)), {"bboxes": []})
            boxes = self._resize_boxes(
                meta.get("bboxes", []), orig_w, orig_h, new_w, new_h
            )

            img = self.img_transform(img_pil)
            mask = self.mask_transform(mask_pil)
            mask = (mask > 0.5).float()

            # FLIP THE MASK
            mask = 1.0 - mask

            boxes = torch.tensor(boxes, dtype=torch.float32)

            return img, mask, boxes

    return DrSAMVesselDataset, kfold_splits, set_global_seed


@app.cell
def _():
    def dice_coef(pred, target, eps=1e-6):
            pred = (pred < 0.5).float()
            target = (target > 0.5).float()
            intersection = (pred * target).sum(dim=(1, 2, 3))
            union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
            dice = (2.0 * intersection + eps) / (union + eps)
            return dice.mean().item()

    def iou_coef(pred, target, eps=1e-6):
        pred = (pred < 0.5).float()
        target = (target > 0.5).float()
        intersection = (pred * target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
        iou = (intersection + eps) / (union + eps)
        return iou.mean().item()


    return


@app.cell
def _(np, torch):
    def train_one_epoch(model, loader, optimizer, device, criterion):
        return 0.0

    def eval_one_epoch(model, loader, device, criterion):
        model.eval()
        dices = []
        ious = []

        with torch.no_grad():
            for imgs, masks, boxes in loader:
                imgs = imgs.to(device)
                masks = masks.to(device)
                B = imgs.size(0)

                preds = model(imgs, boxes)
                targets = masks.float()

                # per-image dice
                intersection = (preds * targets).sum(dim=(1, 2, 3))
                union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
                dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

                # per-image IoU
                i_inter = (preds * targets).sum(dim=(1, 2, 3))
                i_union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - i_inter
                iou = (i_inter + 1e-6) / (i_union + 1e-6)

                dices.append(dice.detach().cpu().numpy())
                ious.append(iou.detach().cpu().numpy())

        all_dices = np.concatenate(dices) if dices else np.array([], dtype=np.float32)
        all_ious = np.concatenate(ious) if ious else np.array([], dtype=np.float32)

        return all_dices, all_ious

    return eval_one_epoch, train_one_epoch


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

    return


@app.cell
def _(
    DataLoader,
    DrSAMSegmenter,
    DrSAMVesselDataset,
    JSONRunLogger,
    MODEL_ID,
    Subset,
    cleanup_run,
    drsam_collate_fn,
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
        csv_logger_path=None,   # no longer used per-fold; JSONRunLogger used instead
        seed=42,
        image_size=(512, 512),
        batch_size=4,
        num_epochs=50,
        lr=1e-3,
        weight_decay=1e-5,
        num_workers=4,
        device=None,
        all_fractions=[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0],
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        set_global_seed(seed)

        # -------------------------
        # 1) Dataset + single test split
        # -------------------------
        metadata_path = os.path.join(os.path.dirname(images_dir), "metadata.json")
        full_dataset = DrSAMVesselDataset(
            images_dir,
            masks_dir,
            metadata_path=metadata_path,
            image_size=image_size,
        )

        # train_val_set: everything except held-out test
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
                collate_fn=drsam_collate_fn,
            )
            val_loader = DataLoader(
                val_set,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                collate_fn=drsam_collate_fn,
            )
            test_loader = DataLoader(
                test_set_fold,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                collate_fn=drsam_collate_fn,
            )

            # -------------------------
            # 3) MODEL + optim per fold
            # -------------------------
            SAM_CHECKPOINT = "/paper1/SAM/sam_vit_b_01ec64.pth"
            model = DrSAMSegmenter(
                sam_model_type="vit_b",
                sam_checkpoint=SAM_CHECKPOINT,
                device=device,
                prob_threshold=0.5,
                num_random_samples=100,
                selection_radius=15,
                exclude_radius=25,
                second_point_selection_radius=80,
                num_points_total=5,
                iterative_rounds=3,
            ).to(device)

            # Set your actual loss and optimizer here
            criterion = 'None'
            optimizer = 'None'

            # Fold-specific run_id
            base_run_id = (
                run_id_prefix
                or f"{MODEL_ID.lower()}_frac{data_fraction}_seed{seed}"
            )
            fold_run_id = f"{base_run_id}_fold{fold}"

            # -------------------------
            # 4) Logging setup
            # -------------------------
            hparams = {
                "model": MODEL_ID.lower(),
                "flipped_mask": True,
                "sam_model_type": "vit_b",
                "sam_model_checkpoint": "sam_vit_b_01ec64",
                "prompting": "custom_positive_points",
                "num_positive_points": 5,
                "iterative_rounds": 3,
                "image_size": f"{image_size[0]}x{image_size[1]}",
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "lr": None,
                "weight_decay": None,
                "optimizer": None,
                "loss": None,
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
                project="PaperOne",  # shared project name for your group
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

            # -------------------------
            # 5) Training loop per fold
            # -------------------------
            desc = (
                f"{fold_run_id} ("
                f"Train={len(train_set)}, Val={len(val_set)}, Test={len(test_set_fold)})"
            )

            epoch_bar = tqdm(
                range(1, num_epochs + 1),
                desc=desc,
                unit="epoch",
            )

            for epoch in epoch_bar:
                train_loss = train_one_epoch(
                    model, train_loader, optimizer, device, criterion
                )
                #val_dice, val_iou = eval_one_epoch(
                #    model, val_loader, device, criterion
                #)

                #epoch_bar.set_postfix(
                #    {
                #        "val_dice": f"{val_dice.mean():.4f}",
                #        "val_iou": f"{val_iou.mean():.4f}",
                #    }
                #)

                # If you want to log train loss, uncomment this section once criterion is set
                # logger.log_epoch(
                #     epoch=epoch,
                #     split="train",
                #     metrics={"loss": float(train_loss)},
                # )
                #logger.log_epoch(
                #    epoch=epoch,
                #    split="val",
                #    metrics={
                #        "dice": float(val_dice.mean()),
                #        "iou": float(val_iou.mean()),
                #    },
                #)
                #wandb.log(
                #    {
                #        "epoch": epoch,
                #        # "train/loss": float(train_loss),
                #        "val/dice": float(val_dice.mean()),
                #        "val/iou": float(val_iou.mean()),
                #        "data_fraction": float(data_fraction),
                #        "fold": fold,
                #    },
                #    step=epoch,
                #)

            # -------------------------
            # 6) Test eval per fold
            # -------------------------
            test_dices, test_ious = eval_one_epoch(
                model,
                test_loader,
                device,
                criterion,
            )

            per_image_metrics = []
            test_table = wandb.Table(columns=["image_index", "dice", "iou"])

            for i, (dice_i, iou_i) in enumerate(zip(test_dices, test_ious)):
                row = {
                    "image_index": int(test_indices[i]),
                    "dice": float(dice_i),
                    "iou": float(iou_i),
                }
                per_image_metrics.append(row)
                test_table.add_data(
                    row["image_index"],
                    row["dice"],
                    row["iou"],
                )

                print(
                    f"[{fold_run_id}] TEST image {i:04d}: "
                    f"Dice={row['dice']:.4f} "
                    f"IoU={row['iou']:.4f}"
                )

            logger.log_epoch(
                epoch=num_epochs + 1,
                split="test",
                metrics={
                    "per_image": per_image_metrics,
                },
            )

            wandb.log(
                {
                    "test/per_image_metrics": test_table,
                    "test/dice_mean": float(test_dices.mean()),
                    "test/iou_mean": float(test_ious.mean()),
                }
            )
            wandb.log(
                {
                    "test/dice": float(test_dices.mean()),
                    "test/iou": float(test_ious.mean()),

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
                optimizer=None,
                run_id=fold_run_id,
                epoch=num_epochs,
                best_metric=test_dices.mean(),  # or best_val_dice if you track it
                out_dir="/paper1/SAM/models",
            )

            wandb.save(json_path)
            wandb_run.finish()
            cleanup_run(model)

            fold_results.append(
                {

                    "fold": fold,
                    "test_dice": float(test_dices.mean()),
                    "test_iou": float(test_ious.mean()),
                    "log_path": json_path,
                    "checkpoint_path": ckpt_path,
                }
            )

        # -------------------------
        # 7) Aggregate over folds
        # -------------------------
        n_runs = len(fold_results)
        avg_test_dice = sum(fr["test_dice"] for fr in fold_results) / n_runs
        avg_test_iou = sum(fr["test_iou"] for fr in fold_results) / n_runs

        return {
            "fold_results": fold_results,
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
                seed=seed,                  # keep same seed so test split and fold assignment stay reproducible
                image_size=(384, 384),
                batch_size=16,
                num_epochs=1,
                lr=1e-4,
                weight_decay=1e-5,
                num_workers=4,
            )
    return


if __name__ == "__main__":
    app.run()
