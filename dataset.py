from pathlib import Path
import cv2
import torch
from torch.utils.data import Dataset


class RemoteSensingDataset(Dataset):
    def __init__(self, image_dir, mask_dir):

        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)

        self.images = []

        for img in self.image_dir.glob("*.tif"):

            mask = self.mask_dir / img.name

            if mask.exists():
                self.images.append(img)

        print(f"Found {len(self.images)} image-mask pairs")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        image_path = self.images[idx]
        mask_path = self.mask_dir / image_path.name

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), 0)

        image = cv2.resize(image, (512, 512))
        mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

        image = torch.tensor(image).permute(2, 0, 1).float() / 255.0
        mask = torch.tensor(mask).long()

        return image, mask