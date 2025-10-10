import torch
import torchvision
from dataset import CarvanaDataset
from torch.utils.data import DataLoader
import os
import numpy as np
from PIL import Image

def save_checkpoint(state, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)

def load_checkpoint(checkpoint, model):
    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint["state_dict"])

def get_loaders(
    train_dir,
    train_maskdir,
    val_dir,
    val_maskdir,
    batch_size,
    train_transform,
    val_transform,
    num_workers=4,
    pin_memory=True,
):
    train_ds = CarvanaDataset(
        image_dir=train_dir,
        mask_dir=train_maskdir,
        transform=train_transform,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
    )

    val_ds = CarvanaDataset(
        image_dir=val_dir,
        mask_dir=val_maskdir,
        transform=val_transform,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
    )

    return train_loader, val_loader

def check_accuracy(loader, model, device="cuda"):
    num_correct = 0
    num_pixels = 0
    dice_score = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)
            # preds = torch.sigmoid(model(x))
            # preds = (preds > 0.5).float()
            preds = torch.argmax(model(x), 1)
            num_correct += (preds == y).sum()
            num_pixels += torch.numel(preds)
            dice_score += (2 * (preds * y).sum()) / (
                (preds + y).sum() + 1e-8
            )

    print(
        f"Got {num_correct}/{num_pixels} with acc {num_correct/num_pixels*100:.2f}"
    )
    print(f"Dice score: {dice_score/len(loader)}")
    model.train()

@torch.no_grad()
def save_predictions_as_imgs(loader, model, folder, device="cuda", n_classes=None, colorize=False):
    """
    Saves predicted masks for a few batches.
    - If colorize=False: saves grayscale class-index images normalized to [0,1].
    - If colorize=True: applies a fixed palette and saves RGB PNGs via PIL.
    """
    model.eval()
    os.makedirs(folder, exist_ok=True)

    # simple palette for up to 20 classes
    palette = np.array([
        [0,0,0], [128,0,0], [0,128,0], [128,128,0], [0,0,128],
        [128,0,128], [0,128,128], [128,128,128], [64,0,0], [192,0,0],
        [64,128,0], [192,128,0], [64,0,128], [192,0,128], [64,128,128],
        [192,128,128], [0,64,0], [128,64,0], [0,192,0], [128,192,0]
    ], dtype=np.uint8)

    idx = 0
    for x, _ in loader:
        x = x.to(device)
        logits = model(x)                # [B,C,H,W]
        preds = logits.argmax(1).cpu()   # [B,H,W], Long

        if not colorize:
            # grayscale: map class indices to [0,1] for saving as single-channel
            if n_classes is None:
                # best-effort guess
                n_classes = int(preds.max().item()) + 1
            pred_float = (preds.float() / max(n_classes - 1, 1)).unsqueeze(1)  # [B,1,H,W], float
            torchvision.utils.save_image(pred_float, os.path.join(folder, f"pred_{idx:04d}.png"))
        else:
            # colorize each mask and save
            for b in range(preds.shape[0]):
                m = preds[b].numpy()  # HxW
                # clamp in case of any surprise
                m = np.clip(m, 0, min(len(palette)-1, m.max()))
                rgb = palette[m]      # HxWx3
                img = Image.fromarray(rgb)
                img.save(os.path.join(folder, f"pred_{idx:04d}.png"))
                idx += 1
            continue  # skip idx update below

        idx += 1

    model.train()