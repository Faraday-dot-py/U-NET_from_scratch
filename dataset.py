import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

class CarvanaDataset(Dataset):
    """
    Multi-class–safe dataset:
      - Converts any mask palette/values to contiguous class indices [0..K-1].
      - Returns image: HxWx3 uint8, mask: HxW int64 (class indices).
      - Expects your Albumentations pipeline to use INTER_NEAREST for masks.
    """
    def __init__(self, image_dir, mask_dir, transform=None, mask_suffix=".png"):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.mask_suffix = mask_suffix

        # Stable ordering
        self.images = sorted([f for f in os.listdir(image_dir)
                              if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        # Build a global value->index map so classes are consistent across the dataset
        self.value_map, self.inverse_lut = self._build_value_map()

    def __len__(self):
        return len(self.images)

    def _build_value_map(self):
        """Scan all masks once and create a consistent mapping to 0..K-1."""
        unique_vals = set()
        for fname in self.images:
            stem, _ = os.path.splitext(fname)
            mask_path = os.path.join(self.mask_dir, stem + self.mask_suffix)
            # Load as-is, single-channel; don't normalize
            m = np.array(Image.open(mask_path).convert("L"))
            unique_vals.update(np.unique(m).tolist())

        # Sort for deterministic mapping
        sorted_vals = sorted(unique_vals)
        value_map = {v: i for i, v in enumerate(sorted_vals)}

        # Build a fast LUT for 0..255 grayscale values
        lut = np.full(256, -1, dtype=np.int64)
        for v, i in value_map.items():
            if 0 <= int(v) <= 255:
                lut[int(v)] = i
        return value_map, lut

    def __getitem__(self, index):
        img_name = self.images[index]
        stem, _ = os.path.splitext(img_name)
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, stem + self.mask_suffix)

        # Load image RGB (uint8) and mask grayscale (uint8)
        image = np.array(Image.open(img_path).convert("RGB"))
        mask_raw = np.array(Image.open(mask_path).convert("L"))

        # Map arbitrary grayscale values -> contiguous class indices [0..K-1]
        # Using LUT for speed; will raise if an unexpected value appears.
        mapped = self.inverse_lut[mask_raw]
        if (mapped < 0).any():
            # There are unseen label values not in the initial map (e.g., corrupted/augmented masks)
            unseen = np.unique(mask_raw[mapped < 0])
            raise ValueError(
                f"Mask at {mask_path} contains unseen label values {unseen}. "
                f"Known: {sorted(self.value_map.keys())}. "
                "Ensure masks use only the expected palette and use nearest-neighbor for all mask resizes/rotations."
            )
        mask = mapped.astype(np.int64)  # dtype expected by CrossEntropyLoss targets

        if self.transform is not None:
            # Albumentations expects 'mask' to be class indices; it will keep them intact if you use INTER_NEAREST.
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask
