import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models.video import r3d_18, R3D_18_Weights
from tqdm import tqdm
import json
import time

from Dataset_Loaders.AIDEUnified_Dataset import AIDEUnifiedDataset

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name = "driver_action_r3d18_4fr_val.pth"
    os.makedirs("Saved_Models", exist_ok=True)
    model_path = os.path.join("Saved_Models", model_name)

    # Load pretrained 3D ResNet-18
    model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
    model.fc = nn.Linear(model.fc.in_features, 7)  # 7 driver actions
    model = model.to(device)

    print("> Model is on:", next(model.parameters()).device)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"> Loaded model from {model_path}")
    else:
        print("> Starting new model training...")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    BASE_LR = 1e-4
    WARMUP_EPOCHS = 5

    optimizer = optim.AdamW(model.parameters(), lr=BASE_LR * 0.1, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    train_dataset = AIDEUnifiedDataset("data/training.csv", task="driver_action", scale_by_frames=False, num_frames=4)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, pin_memory=True, num_workers=4)

    val_dataset = AIDEUnifiedDataset("data/validation.csv", task="driver_action", scale_by_frames=False, num_frames=4)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, pin_memory=True, num_workers=4)

    EPOCHS = 50
    best_val_acc = 0
    patience = 10
    no_improve_epochs = 0

    for epoch in range(EPOCHS):
        start = time.time()

        if epoch < WARMUP_EPOCHS:
            warmup_lr = BASE_LR * (epoch + 1) / WARMUP_EPOCHS
            for g in optimizer.param_groups:
                g["lr"] = warmup_lr

        model.train()
        total_loss = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
        for videos, labels in train_bar:
            videos, labels = videos.to(device), labels.to(device)  # videos: [B, 3, T, H, W]

            optimizer.zero_grad()
            outputs = model(videos)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]")
        with torch.no_grad():
            for videos, labels in val_bar:
                videos, labels = videos.to(device), labels.to(device)
                outputs = model(videos)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = 100 * correct / total
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Time: {int(time.time()-start)}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)
            print(f"Model saved. Best val acc: {best_val_acc:.2f}%")
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print("Early stopping.")
                break

    print("Training complete.")