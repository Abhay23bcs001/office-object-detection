import torch
from torch import nn

CLASSES = ['Stapler', 'Pen', 'Pencil', 'Glasses']
SIZE = 224

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

class OfficeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128),
            block(128, 256), block(256, 256), nn.AdaptiveAvgPool2d(4))
        self.class_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4096, 4))
        self.box_head = nn.Linear(4096, 4)

    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return self.class_head(f), torch.sigmoid(self.box_head(f))

def iou(a, b):
    lt = torch.max(a[:, :2], b[:, :2])
    rb = torch.min(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(1)
    area = lambda z: (z[:, 2:] - z[:, :2]).clamp(min=0).prod(1)
    return inter / (area(a) + area(b) - inter + 1e-9)
