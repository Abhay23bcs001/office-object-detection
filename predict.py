import argparse, csv
from pathlib import Path
import torch
from PIL import Image, ImageOps
from dataset import to_tensor
from model import OfficeNet, CLASSES

p = argparse.ArgumentParser()
p.add_argument('--input_dir', required=True)
p.add_argument('--output', default='predictions.csv')
p.add_argument('--weights', default=str(Path(__file__).parent/'best.pt'))
a = p.parse_args()

ck = torch.load(a.weights, map_location='cpu', weights_only=True)
model = OfficeNet(); model.load_state_dict(ck['model']); model.eval()
mean = torch.tensor(ck['mean']).view(3, 1, 1)
std = torch.tensor(ck['std']).view(3, 1, 1)

files = sorted(f for f in Path(a.input_dir).iterdir()
               if f.suffix.lower() in {'.jpg', '.jpeg', '.png'})
with open(a.output, 'w', newline='') as out, torch.no_grad():
    w = csv.writer(out)
    w.writerow(['filename', 'label', 'xmin', 'ymin', 'xmax', 'ymax'])
    for f in files:
        img = ImageOps.exif_transpose(Image.open(f)).convert('RGB')
        W, H = img.size
        c, b = model(((to_tensor(img) - mean)/std)[None])
        x1, y1, x2, y2 = b[0].tolist()
        w.writerow([f.name, CLASSES[c.argmax().item()],
                    round(min(x1, x2)*W), round(min(y1, y2)*H),
                    round(max(x1, x2)*W), round(max(y1, y2)*H)])
print('Done:', len(files), 'images')
