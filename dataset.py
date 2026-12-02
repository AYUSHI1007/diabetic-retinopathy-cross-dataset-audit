import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import pandas as pd

class RetinalDataset(Dataset):
    def __init__(self, csv_file, image_dir="data/processed", is_train=True):
        self.df = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.is_train = is_train

        # Medical retinal augmentations
        if self.is_train:
            self.transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.RandomRotation(degrees=30),
                T.ColorJitter(brightness=0.1, contrast=0.1),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])
        grade = int(row["grade"])

        img_path = os.path.join(self.image_dir, f"{img_id}.png")
        if not os.path.exists(img_path):
            img_path = os.path.join(self.image_dir, f"{img_id}.jpg")

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        return image, torch.tensor(grade, dtype=torch.long)