import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import OfficeDataset
from model import OfficeNet, iou

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--augment', action='store_true', help='Enable custom object-aware augmentations')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='runs/noaug', help='Directory to save outputs')
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    temp_ds = OfficeDataset('/content/dataset', 'train', mean=[0,0,0], std=[1,1,1])
    all_imgs = torch.stack([temp_ds[i][0] for i in range(len(temp_ds))], dim=0)
    mean = all_imgs.mean(dim=(0, 2, 3)).tolist()
    std = all_imgs.std(dim=(0, 2, 3)).tolist()
    print(f"Computed Dataset Channel Mean: {mean}")
    print(f"Computed Dataset Channel Std: {std}")

    train_ds = OfficeDataset('/content/dataset', 'train', mean=mean, std=std, augment=args.augment)
    val_ds = OfficeDataset('/content/dataset', 'val', mean=mean, std=std, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = OfficeNet().to(device)
    class_criterion = nn.CrossEntropyLoss()
    box_criterion = nn.SmoothL1Loss()  
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_iou = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, train_cls_loss, train_box_loss = 0.0, 0.0, 0.0
        for x, y, b in train_loader:
            x, y, b = x.to(device), y.to(device), b.to(device)
            
            optimizer.zero_grad()
            logits, pred_boxes = model(x)
            
            loss_cls = class_criterion(logits, y)
            loss_box = box_criterion(pred_boxes, b)
            loss = loss_cls + 2.0 * loss_box 
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * x.size(0)
            train_cls_loss += loss_cls.item() * x.size(0)
            train_box_loss += loss_box.item() * x.size(0)
            
        scheduler.step()
        
        
        model.eval()
        val_loss, val_cls_loss, val_box_loss = 0.0, 0.0, 0.0
        val_correct, val_total, total_iou = 0, 0, 0.0
        
        with torch.no_grad():
            for x, y, b in val_loader:
                x, y, b = x.to(device), y.to(device), b.to(device)
                logits, pred_boxes = model(x)
                
                loss_cls = class_criterion(logits, y)
                loss_box = box_criterion(pred_boxes, b)
                loss = loss_cls + 2.0 * loss_box
                
                val_loss += loss.item() * x.size(0)
                val_cls_loss += loss_cls.item() * x.size(0)
                val_box_loss += loss_box.item() * x.size(0)
                
                preds = logits.argmax(dim=1)
                val_correct += (preds == y).sum().item()
                val_total += y.size(0)
                
                ious = iou(pred_boxes, b)
                total_iou += ious.sum().item()

        n_train, n_val = len(train_ds), len(val_ds)
        train_loss /= n_train
        val_loss /= n_val
        val_acc = val_correct / val_total
        val_mean_iou = total_iou / n_val

        print(f"Epoch [{epoch}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} (Cls: {train_cls_loss/n_train:.4f}, Box: {train_box_loss/n_train:.4f}) | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val IoU: {val_mean_iou:.4f}")

        if val_mean_iou > best_val_iou:
            best_val_iou = val_mean_iou
            checkpoint = {
                'model': model.state_dict(),
                'mean': mean,
                'std': std,
                'epoch': epoch
            }
            torch.save(checkpoint, save_dir / 'best.pt')
            print(f"   --> Saved new best checkpoint with Val IoU: {best_val_iou:.4f}")

if __name__ == '__main__':
    main()
