# Office Object Detection (PyTorch)
Classifies and localizes one object per image: Stapler, Pen, Pencil, Glasses.
Custom CNN, no pretrained weights.

## Run
pip install -r requirements.txt
python train.py             # without augmentation
python train.py --augment   # with augmentation
python evaluate.py runs/aug
python predict.py --input_dir IMAGES --output predictions.csv

evaluate.py expects the dataset at /content/dataset.

## Test results (89 images)
| Metric | No augmentation | Augmentation |
|---|---|---|
| Accuracy | 89.9% | 88.8% |
| Mean IoU | 0.378 | 0.393 |
| IoU >= 0.5 | 34.8% | 39.3% |

## Limitations
Weak localization; small dataset; glasses images mostly show faces.
