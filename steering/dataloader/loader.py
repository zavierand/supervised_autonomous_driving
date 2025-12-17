from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
import pandas as pd
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

@dataclass
class Parser:
    raw_path: str

    def clean(self) -> Path:
        # Extracts 'IMG/filename.jpg' regardless of Windows/Linux origin
        p = PureWindowsPath(self.raw_path)
        return Path(*p.parts[-2:]) 

@dataclass
class UdacityIndexDataset(Dataset):
    # Added base_dir to help the script find the images on your server
    def __init__(self, index_csv: str | Path, base_dir: str | Path, transform=None):
        self.base_dir = Path(base_dir)
        
        cols = ['center', 'left', 'right', 'steering', 'throttle', 'brake', 'speed']
        df = pd.read_csv(index_csv, names=cols)
    
        # Clean paths to get 'IMG/xxx.jpg'
        self.paths = [str(Parser(p).clean()) for p in df["center"].astype(str).tolist()]
        self.angles = df["steering"].astype(float).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def apply_bev_warp(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        src = np.float32([[w * 0.4, 0], [w * 0.6, 0], [w, h], [0, h]])
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(image, M, (w, h))

    def __getitem__(self, i: int):
        # THE FIX: Prepend the base directory to the relative path
        # This turns 'IMG/abc.jpg' into '/home_shared/.../dataset/IMG/abc.jpg'
        relative_path = Path(self.paths[i])
        full_path = self.base_dir / relative_path
        
        angle = float(self.angles[i])

        img = cv2.imread(str(full_path))
        if img is None:
            # Added absolute() here so you can see exactly where it's looking in the error
            raise FileNotFoundError(f"cv2.imread failed: {full_path.absolute()}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Crop: remove sky and hood
        img = img[60:135, :]
        img = self.apply_bev_warp(img)

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(angle, dtype=torch.float32)