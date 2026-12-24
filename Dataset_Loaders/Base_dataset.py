import pandas as pd
import torch
from torch.utils.data import Dataset
import os
import cv2
from PIL import Image

from .paths import resolve

class BaseDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.paths = pd.read_csv(csv_file)
        for column in self.paths.columns:
            self.paths[column] = self.paths[column].map(resolve)
        self.resize = (224, 224)
        self.transform = transform

    def __getitem__(self, idx, frame_idx=0):
        frame_dir, label_path = self.paths.iloc[idx]

        incar_path = os.path.join(frame_dir, 'incarframes')
        front_path = os.path.join(frame_dir, 'frontframes')

        incar_frames = sorted(
            [os.path.join(incar_path, f) for f in os.listdir(incar_path) if f.endswith('.jpg')],
            key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
        )
        front_frames = sorted(
            [os.path.join(front_path, f) for f in os.listdir(front_path) if f.endswith('.jpg')],
            key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
        )

        frame_idx = min(frame_idx, len(incar_frames) - 1)

        incar_img = cv2.cvtColor(cv2.imread(incar_frames[frame_idx]), cv2.COLOR_BGR2RGB)
        front_img = cv2.cvtColor(cv2.imread(front_frames[frame_idx]), cv2.COLOR_BGR2RGB)

        if self.transform:
            # If using transforms, convert to PIL first
            incar_img = Image.fromarray(incar_img)
            front_img = Image.fromarray(front_img)

            incar_tensor = self.transform(incar_img)
            front_tensor = self.transform(front_img)
        else:
            # No transform: use OpenCV resized NumPy images
            incar_tensor = torch.from_numpy(cv2.resize(incar_img, self.resize)).permute(2, 0, 1).float() / 255.0
            front_tensor = torch.from_numpy(cv2.resize(front_img, self.resize)).permute(2, 0, 1).float() / 255.0

        return incar_tensor, front_tensor
