import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

class ToothDataset(Dataset):
    def __init__(self, images, masks=None):
        self.images, self.masks = images, masks
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        image = torch.from_numpy(self.images[idx].transpose(2,0,1)).float()
        if self.masks is None:
            return image
        mask = torch.from_numpy(self.masks[idx][None,:,:]).float()
        return image, mask

def load_adult_data():
    from datasets import load_dataset
    ds = load_dataset("MedOtter/STS-2D-Tooth")
    labelled, unlabelled = ds["a_pxi_labeled"], ds["a_pxi_unlabeled"]
    xs, ys, xu = [], [], []
    for row in labelled:
        image = np.asarray(row["image"].convert("RGB"))
        mask = np.asarray(row["mask"])
        image = cv2.resize(image, (512,256), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), (512,256), interpolation=cv2.INTER_NEAREST)
        xs.append(image.astype(np.float32)/255.0)
        ys.append((mask > 0).astype(np.float32))
    for row in unlabelled:
        image = np.asarray(row["image"].convert("RGB"))
        image = cv2.resize(image, (512,256), interpolation=cv2.INTER_AREA)
        xu.append(image.astype(np.float32)/255.0)
    return np.asarray(xs,dtype=np.float32), np.asarray(ys,dtype=np.float32), np.asarray(xu,dtype=np.float32)
