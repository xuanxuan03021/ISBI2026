import numpy as np
import openslide

import torch
from torch.utils.data import Dataset

import os
import cv2

def pad_and_resize(image, target_size=448):
    resized = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    return resized

def read_wsi_region(tiff_file, target_size, level=1):
    slide = openslide.OpenSlide(tiff_file)
    dims = slide.level_dimensions[level]
    img = slide.read_region((0, 0), level, dims).convert("RGB")
    img_np = np.array(img)
    return pad_and_resize(img_np, target_size)

class PANDADataset(Dataset):
    def __init__(self, df, image_size, image_folder):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.image_folder = image_folder

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        row = self.df.iloc[index]
        img_id = row.image_id
        label = row.isup_grade

        tiff_file = os.path.join(self.image_folder, f'{img_id}.tiff')
        images = read_wsi_region(tiff_file, self.image_size, level=1)
        
        # Normalize and format to channel-first
        images = images.astype(np.float32) / 255.0
        images = images.transpose(2, 0, 1)

        return torch.tensor(images), label