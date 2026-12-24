import csv, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset
from model import CLASSES, SIZE

def to_tensor(img):
    a = np.array(img.resize((SIZE, SIZE)), dtype=np.float32) / 255
    return torch.from_numpy(a).permute(2, 0, 1)

class OfficeDataset(Dataset):
    def __init__(self, root, split, mean, std, augment=False):
        self.root, self.augment = Path(root), augment
        with open(self.root / 'splits.csv') as f:
            keep = {r['filename'] for r in csv.DictReader(f) if r['split'] == split}
        with open(self.root / 'annotations.csv') as f:
            self.rows = [r for r in csv.DictReader(f) if r['filename'] in keep]
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / 'images' / r['filename']).convert('RGB')
        x1, y1, x2, y2 = (float(r[k]) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        W, H = img.size
        if self.augment:
            l, t = random.random() * x1 * 0.7, random.random() * y1 * 0.7
            rt = W - random.random() * (W - x2) * 0.7
            b = H - random.random() * (H - y2) * 0.7
            img = img.crop((int(l), int(t), int(np.ceil(rt)), int(np.ceil(b))))
            x1, x2, y1, y2 = x1 - int(l), x2 - int(l), y1 - int(t), y2 - int(t)
            W, H = img.size
            if random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                x1, x2 = W - x2, W - x1
            for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                img = enh(img).enhance(random.uniform(0.7, 1.3))
        box = torch.tensor([x1 / W, y1 / H, x2 / W, y2 / H]).clamp(0, 1)
        x = (to_tensor(img) - self.mean) / self.std
        return x, CLASSES.index(r['label']), box
