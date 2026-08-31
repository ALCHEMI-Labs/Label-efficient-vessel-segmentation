import marimo

__generated_with = "0.20.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dataset & Helper Functions
    """)
    return


@app.cell
def _():
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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
    from tqdm.notebook import tqdm

    import torchvision.transforms as T
    from diffusers import UNet2DModel, DDPMScheduler
    import segmentation_models_pytorch as smp


    MODEL_ID = "x0Diffusion"
    csv_logger_path = f"{MODEL_ID.lower()}.csv"

    print(f"Saving to {csv_logger_path}")

    import wandb

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)
    return (
        DDPMScheduler,
        DataLoader,
        Dataset,
        Image,
        KFold,
        MODEL_ID,
        Subset,
        T,
        UNet2DModel,
        device,
        gc,
        json,
        nn,
        np,
        os,
        pd,
        random,
        torch,
        wandb,
    )


@app.cell
def _(T, gc, json, os, pd, torch, wandb):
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


    def tensor_to_pil(img_tensor):
        t = img_tensor.detach().cpu()
        if t.ndim == 3 and t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        if t.min() < 0:
            t = (t + 1.0) / 2.0
        t = t.clamp(0, 1)
        return T.ToPILImage()(t)

    return (
        JSONRunLogger,
        cleanup_run,
        save_model_checkpoint,
        save_wandb_table_to_csv,
        tensor_to_pil,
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
                [f for f in os.listdir(images_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))]
            )
            if len(self.image_files) == 0:
                raise RuntimeError(f"No images found in {images_dir}")

            # Build simple transform: resize, convert to tensor, normalize
            # Typical for U-Net in medical imaging: resize to 256–512 and normalize to [0,1]. (Ronnbeger et al. 2015; common open-source U-Net codebases.)
            self.img_transform = T.Compose([
                T.Resize(image_size),
                T.ToTensor(),
            ])
            self.mask_transform = T.Compose([
                T.Resize(image_size, interpolation=T.InterpolationMode.NEAREST),
                T.ToTensor(),  # will give in [0,1] if mask is 0/255
            ])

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

            img = Image.open(img_path).convert("L")  # X-ray; convert to single channel
            img = img.convert("RGB")  # U-Net here expects 3 channels; you can use 1 if you prefer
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
def _(MODEL_ID):
    def plot_performance_from_json_logs(
        runs_dir="runs",
        out_path=f"{MODEL_ID.lower()}.png",
    ):
        import os, glob, json
        import matplotlib.pyplot as plt
        import numpy as np

        json_files = sorted(glob.glob(os.path.join(runs_dir, "*.json")))
        if len(json_files) == 0:
            raise RuntimeError(f"No JSON logs found in {runs_dir}")

        # metrics[(data_fraction)][run_id]["val"][epoch] -> metrics dict
        metrics = {}

        for jf in json_files:
            with open(jf, "r") as f:
                run_data = json.load(f)

            run_id = run_data.get("run_id", os.path.basename(jf).rsplit(".", 1)[0])
            hparams = run_data.get("hparams", {})
            data_fraction = hparams.get("data_fraction", 1.0)

            # Normalize data_fraction to a plain float
            if isinstance(data_fraction, list) and len(data_fraction) == 1:
                data_fraction = data_fraction[0]
            if isinstance(data_fraction, list):
                data_fraction = float(data_fraction[0])
            data_fraction = float(data_fraction)

            if data_fraction not in metrics:
                metrics[data_fraction] = {}
            if run_id not in metrics[data_fraction]:
                metrics[data_fraction][run_id] = {"val": {}}

            # Only keep validation entries
            for ep_entry in run_data.get("epochs", []):
                epoch = ep_entry["epoch"]
                split = ep_entry["split"]
                mets = ep_entry["metrics"]

                if split == "val":
                    metrics[data_fraction][run_id]["val"][epoch] = mets

        # Three subplots: val loss, val Dice, val IoU
        fig, axes = plt.subplots(1, 3, figsize=(20, 5))
        ax_loss, ax_dice, ax_iou = axes

        fractions_sorted = sorted(metrics.keys())

        for frac in fractions_sorted:
            runs_for_frac = metrics[frac]

            # Collect all validation epochs
            all_epochs = set()
            for run_id, splits in runs_for_frac.items():
                all_epochs.update(splits["val"].keys())
            all_epochs = sorted(e for e in all_epochs if e != 0)

            mean_val_loss = []
            mean_val_dice = []
            mean_val_iou = []

            for ep in all_epochs:
                val_losses, val_dices, val_ious = [], [], []

                for run_id, splits in runs_for_frac.items():
                    if ep in splits["val"]:
                        m = splits["val"][ep]
                        if "loss" in m:
                            val_losses.append(m["loss"])
                        if "dice" in m:
                            val_dices.append(m["dice"])
                        if "iou" in m:
                            val_ious.append(m["iou"])

                mean_val_loss.append(
                    float(np.mean(val_losses)) if val_losses else np.nan
                )
                mean_val_dice.append(
                    float(np.mean(val_dices)) if val_dices else np.nan
                )
                mean_val_iou.append(
                    float(np.mean(val_ious)) if val_ious else np.nan
                )

            all_epochs_arr = np.array(all_epochs, dtype=float)

            # Loss curve
            ax_loss.plot(
                all_epochs_arr,
                mean_val_loss,
                linestyle="-",
                marker="",
                label=f"Val loss (frac={frac})",
            )

            # Dice curve
            ax_dice.plot(
                all_epochs_arr,
                mean_val_dice,
                linestyle="-",
                marker="",
                label=f"Val Dice (frac={frac})",
            )

            # IoU curve
            ax_iou.plot(
                all_epochs_arr,
                mean_val_iou,
                linestyle="-",
                marker="",
                label=f"Val IoU (frac={frac})",
            )

        ax_loss.set_title("Validation Loss vs. Epoch")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.legend()

        ax_dice.set_title("Validation Dice vs. Epoch")
        ax_dice.set_xlabel("Epoch")
        ax_dice.set_ylabel("Dice coefficient")
        ax_dice.legend()

        ax_iou.set_title("Validation IoU vs. Epoch")
        ax_iou.set_xlabel("Epoch")
        ax_iou.set_ylabel("Intersection over Union")
        ax_iou.legend()

        fig.suptitle(f"{MODEL_ID} Validation Performance per Dataset Fraction")
        fig.tight_layout()

        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved performance plot to {out_path}")

        return out_path

    return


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Training
    """)
    return


@app.cell
def _(Image, mo, np, tensor_to_pil, torch):
    def train_one_epoch_diffusion(model, noise_scheduler, loader, optimizer, device, criterion):
        model.train()
        running_loss = 0.0

        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            B = masks.size(0)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (B,), device=device
            ).long()

            noise = torch.randn_like(masks.float())
            noisy_masks = noise_scheduler.add_noise(masks.float(), noise, timesteps)

            concat_input = torch.cat([noisy_masks, imgs], dim=1)

            optimizer.zero_grad()
            logits_x0 = model(concat_input, timesteps).sample

            seg_loss = criterion(logits_x0, masks)

            probs = torch.sigmoid(logits_x0)
            target_masks = masks.float()

            loss = seg_loss
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * B

        return running_loss / len(loader.dataset)


    def eval_one_epoch_diffusion(model, noise_scheduler, loader, device, criterion):
        model.eval()
        running_loss = 0.0
        dices = []
        ious = []

        with torch.no_grad():
            for imgs, masks in loader:
                imgs = imgs.to(device)
                masks = masks.to(device)

                B = masks.size(0)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (B,), device=device
                ).long()

                noise = torch.randn_like(masks.float())
                noisy_masks = noise_scheduler.add_noise(masks.float(), noise, timesteps)

                concat_input = torch.cat([noisy_masks, imgs], dim=1)
                logits_x0 = model(concat_input, timesteps).sample

                loss = criterion(logits_x0, masks)
                running_loss += loss.item() * B

                probs = torch.sigmoid(logits_x0)
                preds = (probs > 0.5).float()
                targets = masks.float()

                intersection = (preds * targets).sum(dim=(1, 2, 3))
                union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
                dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

                i_inter = (preds * targets).sum(dim=(1, 2, 3))
                i_union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - i_inter
                iou = (i_inter + 1e-6) / (i_union + 1e-6)

                dices.append(dice.cpu().numpy())
                ious.append(iou.cpu().numpy())

        avg_loss = running_loss / len(loader.dataset)
        avg_dice = float(np.concatenate(dices).mean()) if dices else 0.0
        avg_iou = float(np.concatenate(ious).mean()) if ious else 0.0

        return avg_loss, avg_dice, avg_iou

    def test_one_epoch_diffusion_multistep(
        model,
        noise_scheduler,
        loader,
        device,
        criterion,
        timesteps=1000,
    ):
        model.eval()

        losses = []
        dices = []
        ious = []

        with torch.no_grad():
            total_batches = len(loader)
            label = f"Diffusion test ({timesteps} steps)"

            with mo.status.progress_bar(
                total=total_batches,
                title=label,
                subtitle="batch",
            ) as bar:
                for batch_idx, (imgs, masks) in enumerate(loader, start=1):
                    imgs = imgs.to(device)
                    masks = masks.to(device)
                    B, _, H, W = masks.shape

                    x = torch.randn_like(masks.float())

                    noise_scheduler.set_timesteps(timesteps)

                    last_output = None
                    for t in noise_scheduler.timesteps:
                        concat_input = torch.cat([x, imgs], dim=1)
                        last_output = model(concat_input, t).sample
                        x = noise_scheduler.step(
                            model_output=last_output,
                            timestep=t,
                            sample=x,
                        ).prev_sample

                    logits_x0 = last_output

                    probs = torch.sigmoid(logits_x0)
                    preds = (probs > 0.5).float()
                    targets = masks.float()

                    # per-image loss
                    batch_losses = []
                    for i in range(B):
                        sample_loss = criterion(
                            logits_x0[i:i+1],
                            masks[i:i+1],
                        )
                        batch_losses.append(float(sample_loss.item()))
                    batch_losses = np.array(batch_losses, dtype=np.float32)

                    # per-image dice
                    intersection = (preds * targets).sum(dim=(1, 2, 3))
                    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
                    dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

                    # per-image IoU
                    i_inter = (preds * targets).sum(dim=(1, 2, 3))
                    i_union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - i_inter
                    iou = (i_inter + 1e-6) / (i_union + 1e-6)

                    losses.append(batch_losses)
                    dices.append(dice.detach().cpu().numpy())
                    ious.append(iou.detach().cpu().numpy())

                    all_losses = np.concatenate(losses) if losses else np.array([], dtype=np.float32)
                    all_dices = np.concatenate(dices) if dices else np.array([], dtype=np.float32)
                    all_ious = np.concatenate(ious) if ious else np.array([], dtype=np.float32)

                    avg_loss_so_far = float(all_losses.mean()) if len(all_losses) else 0.0
                    avg_dice_so_far = float(all_dices.mean()) if len(all_dices) else 0.0
                    avg_iou_so_far = float(all_ious.mean()) if len(all_ious) else 0.0

                    bar.update(
                        increment=1,
                        title=label,
                        subtitle=(
                            f"loss={avg_loss_so_far:.4f} "
                            f"dice={avg_dice_so_far:.4f} "
                            f"iou={avg_iou_so_far:.4f}"
                        ),
                    )

        all_losses = np.concatenate(losses) if losses else np.array([], dtype=np.float32)
        all_dices = np.concatenate(dices) if dices else np.array([], dtype=np.float32)
        all_ious = np.concatenate(ious) if ious else np.array([], dtype=np.float32)

        return all_losses, all_dices, all_ious

    def show_diffusion_samples_grid(model, noise_scheduler, loader, device, num_samples=3, timesteps=1000):
        model.eval()

        imgs_batch, masks_batch = next(iter(loader))
        imgs_batch = imgs_batch.to(device)
        masks_batch = masks_batch.to(device)

        num_samples = min(num_samples, imgs_batch.size(0))

        rows = []
        with torch.no_grad():
            for i in range(num_samples):
                img = imgs_batch[i].unsqueeze(0)
                mask_gt = masks_batch[i].unsqueeze(0)
                B, _, H, W = mask_gt.shape

                x = torch.randn_like(mask_gt.float())

                noise_scheduler.set_timesteps(timesteps)
                for t in noise_scheduler.timesteps:
                    concat_input = torch.cat([x, img], dim=1)
                    model_output = model(concat_input, t).sample
                    x = noise_scheduler.step(
                        model_output=model_output,
                        timestep=t,
                        sample=x,
                    ).prev_sample

                logits_pred = x
                probs_pred = torch.sigmoid(logits_pred)
                mask_pred = (probs_pred > 0.5).float()

                pil_img = tensor_to_pil(img[0])
                pil_mask_gt = tensor_to_pil(mask_gt[0])
                pil_mask_pred = tensor_to_pil(mask_pred[0])

                rows.append([pil_img, pil_mask_gt, pil_mask_pred])

        if not rows:
            return

        w, h = rows[0][0].size
        grid_cols = 3
        grid_rows = len(rows)

        grid = Image.new("RGB", (w * grid_cols, h * grid_rows), color=(0, 0, 0))

        for r, (img, m_gt, m_pred) in enumerate(rows):
            grid.paste(img, (0, r * h))
            grid.paste(m_gt.convert("RGB"), (w, r * h))
            grid.paste(m_pred.convert("RGB"), (2 * w, r * h))

        grid  # last expression: marimo will render this image



    return (
        eval_one_epoch_diffusion,
        show_diffusion_samples_grid,
        test_one_epoch_diffusion_multistep,
        train_one_epoch_diffusion,
    )


@app.cell
def _(DDPMScheduler, UNet2DModel):
    def create_seg_diffusion_unet(image_size: tuple[int, int]):
        H, W = image_size
        assert H == W, "UNet2DModel sample_size expects square images; use H==W."
        # 1 channel for noisy mask + 3 channels for angiogram = 4
        unet = UNet2DModel(
            sample_size=H,
            in_channels=4,   # [noisy_mask, image_rgb]
            out_channels=1,  # predict clean mask logits
            layers_per_block=2,
            block_out_channels=(64, 128, 256, 512),
            down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D", "UpBlock2D"),
        )
        return unet


    def create_ddpm_scheduler(num_train_timesteps: int = 1000):
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_start=1e-4,
            beta_end=0.02,
            beta_schedule="linear",
            prediction_type="sample",  # x0 prediction
        )
        return noise_scheduler


    return create_ddpm_scheduler, create_seg_diffusion_unet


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
    JSONRunLogger,
    MODEL_ID,
    Subset,
    cleanup_run,
    create_ddpm_scheduler,
    create_seg_diffusion_unet,
    eval_one_epoch_diffusion,
    kfold_splits,
    mo,
    os,
    save_model_checkpoint,
    save_wandb_table_to_csv,
    set_global_seed,
    show_diffusion_samples_grid,
    test_one_epoch_diffusion_multistep,
    torch,
    train_one_epoch_diffusion,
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

        # 1) Load full dataset and hold out a test set once
        full_dataset = DrSAMVesselDataset(
            images_dir, masks_dir, image_size=image_size
        )

        base_run_id = (
            run_id_prefix
            or f"{MODEL_ID.lower()}_frac{data_fraction}_seed{seed}"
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

            train_timesteps = 1000
            eval_timesteps = 100

            model = create_seg_diffusion_unet(image_size=image_size).to(device)
            noise_scheduler = create_ddpm_scheduler(
                num_train_timesteps=train_timesteps
            )
            criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=lr, weight_decay=weight_decay
            )

            fold_run_id = f"{base_run_id}_fold{fold}"

            hparams = {
                "model": MODEL_ID.lower(),
                "flipped_mask": True,
                "image_size": f"{image_size[0]}x{image_size[1]}",
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "optimizer": "Adam",
                "loss": "BCEWithLogitsLoss + Dice",
                "noise_scheduler": "DDPMScheduler",
                "prediction_type": "x0",
                "train_timesteps": train_timesteps,
                "eval_timesteps": eval_timesteps,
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

            desc = (
                f"{fold_run_id} ("
                f"Train={len(train_set)}, Val={len(val_set)}, Test={len(test_set_fold)})"
            )

            with mo.status.progress_bar(total=num_epochs, title=desc) as bar:
                for epoch in range(1, num_epochs + 1):
                    train_loss = train_one_epoch_diffusion(
                        model,
                        noise_scheduler,
                        train_loader,
                        optimizer,
                        device,
                        criterion,
                    )

                    val_loss, val_dice, val_iou = eval_one_epoch_diffusion(
                        model, noise_scheduler, val_loader, device, criterion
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
                            "loss": float(val_loss),
                            "dice": float(val_dice),
                            "iou": float(val_iou),
                        },
                    )

                    wandb.log(
                        {
                            "epoch": epoch,
                            "train/loss": float(train_loss),
                            "val/loss": float(val_loss),
                            "val/dice": float(val_dice),
                            "val/iou": float(val_iou),
                            "data_fraction": float(data_fraction),

                            "fold": fold,
                        },
                        step=epoch,
                    )

                    bar.update(
                        increment=1,
                        title=desc,
                        subtitle=(
                            f"train_loss={train_loss:.4f} "
                            f"val_loss={val_loss:.4f} "
                            f"val_dice={val_dice:.4f} "
                            f"val_iou={val_iou:.4f}"
                        ),
                    )

            # test after training for this fold
            test_losses, test_dices, test_ious = test_one_epoch_diffusion_multistep(
                model,
                noise_scheduler,
                test_loader,
                device,
                criterion,
                timesteps=eval_timesteps,
            )

            # per‑image logging (kept from your original implementation)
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

            csv_path = os.path.join("/paper1/test_csvs", f"{fold_run_id}_test_per_image_metrics.csv")
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            save_wandb_table_to_csv(test_table, csv_path)

            json_path = logger.save()

            grid = show_diffusion_samples_grid(
                model=model,
                noise_scheduler=noise_scheduler,
                loader=test_loader,
                device=device,
                num_samples=3,
                timesteps=eval_timesteps,
            )

            ckpt_path = save_model_checkpoint(
                model=model,
                optimizer=optimizer,
                run_id=fold_run_id,
                epoch=num_epochs,
                best_metric=test_dices.mean(),
                out_dir="/paper1/x0Diffusion/models",
            )


            wandb.save(json_path)
            wandb_run.finish()
            cleanup_run(model)

            fold_results.append(
                {

                    "fold": fold,
                    "run_id": fold_run_id,
                    "test_loss": float(test_losses.mean()),
                    "test_dice": float(test_dices.mean()),
                    "test_iou": float(test_ious.mean()),
                    "log_path": json_path,
                    "checkpoint_path": ckpt_path,
                    "grid": grid,
                }
            )

        # aggregate across folds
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
def _(MODEL_ID, device, os, run_experiment):
    _DATA_ROOT = "/paper1/benchmarkDataset/"
    IMAGES_DIR = os.path.join(_DATA_ROOT, "images")
    MASKS_DIR = os.path.join(_DATA_ROOT, "masks")

    fractions = [0.05, 0.1, 0.25]

    seeds = [1,2,3,4,5]
    for seed in seeds:
        for frac in fractions:
            results = run_experiment(
                images_dir=IMAGES_DIR,
                masks_dir=MASKS_DIR,
                data_fraction=frac,
                k_folds=5,
                val_frac=0.2,         # add
                run_id_prefix=f"{MODEL_ID.lower()}_frac{frac}_seed{seed}",
                seed=seed,
                image_size=(384, 384),
                batch_size=16,
                num_epochs=50,
                lr=1e-4,
                weight_decay=1e-5,
                num_workers=0,
                device=device,
            )
    return


if __name__ == "__main__":
    app.run()
