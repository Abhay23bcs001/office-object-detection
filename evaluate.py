import sys
from pathlib import Path
import torch
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from dataset import OfficeDataset
from model import OfficeNet, CLASSES, SIZE, iou

run = Path(sys.argv[1])
ck = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
model = OfficeNet(); model.load_state_dict(ck['model']); model.eval()
ds = OfficeDataset('/content/dataset', 'test', ck['mean'], ck['std'])

cm, res = torch.zeros(4, 4, dtype=torch.int), []
with torch.no_grad():
    for i in range(len(ds)):
        x, y, b = ds[i]
        c, bb = model(x[None])
        pred, v = c.argmax().item(), iou(bb, b[None]).item()
        cm[y, pred] += 1
        res.append((i, y, pred, v, b, bb[0]))

n = len(res)
print('Accuracy:', cm.diag().sum().item()/n)
print('Mean IoU:', sum(r[3] for r in res)/n)
print('IoU>=0.5:', sum(r[3] >= 0.5 for r in res)/n)
print('Correct class AND IoU>=0.5:', sum(r[1] == r[2] and r[3] >= 0.5 for r in res)/n)
print('Confusion matrix (rows=true)', CLASSES, '\n', cm)

bad = [r for r in res if r[1] != r[2] or r[3] < 0.5]
good = [r for r in res if r not in bad]
show = bad[:3] + good[:5]
show += bad[3:3 + 8 - len(show)]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
mean, std = ds.mean, ds.std
for ax, (i, y, pred, v, gt, pb) in zip(axes.flat, show):
    ax.imshow((ds[i][0]*std + mean).clamp(0, 1).permute(1, 2, 0))
    for box, col in ((gt, 'lime'), (pb, 'red')):
        x1, y1, x2, y2 = (box*SIZE).tolist()
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=col, lw=2))
    ax.set_title(f'{CLASSES[y]} -> {CLASSES[pred]}, IoU {v:.2f}')
    ax.axis('off')
plt.tight_layout(); plt.savefig(run/'examples.png')
