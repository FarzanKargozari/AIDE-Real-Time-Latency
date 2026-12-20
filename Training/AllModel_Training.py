import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tqdm import tqdm
import time
import json
from sklearn.metrics import classification_report

from Models.FullClassifierModel import AllClassifier_V2
from Dataset_Loaders.AIDEUnified_Dataset import AIDEUnifiedDataset

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

MULTI_LABELS = ["Driving Assist", "Enhance Breakreadiness", "Recommend Rest", "Reduce Cognitive Load"]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model_name = "full_input_model_v3.pth"
    model_path = os.path.join("Saved_Models", model_name)

    model = AllClassifier_V2(
        num_emotion_classes=5,
        num_traffic_classes=3,
        num_driver_classes=7,
        num_vehicle_classes=5
    ).to(device)
    print("> Model is on:", next(model.parameters()).device)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"> Loaded existing model from {model_path}")
    else:
        print(f"> No model found at {model_path}, starting new training...")

    with open("data/multi_label_distribution_manual.json", "r") as f:
        stats = json.load(f)

    weights_by_name = stats["positive_weights"]
    pos_weights = [weights_by_name[label] for label in MULTI_LABELS]
    pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    BASE_LR = 1e-4
    WARMUP_EPOCHS = 5
    optimizer = optim.AdamW(model.parameters(), lr=BASE_LR * 0.1, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

    train_dataset = AIDEUnifiedDataset("data/training.csv", task="all", scale_by_frames=True, skip_json_path="data/combined_suspected_folders.json")
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, pin_memory=True, num_workers=4)

    val_dataset = AIDEUnifiedDataset("data/testing.csv", task="all", scale_by_frames=True, skip_json_path="data/combined_suspected_folders.json")
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, pin_memory=True, num_workers=4)

    EPOCHS = 200
    best_val_acc = 0.0
    patience = 20
    no_improve_epochs = 0

    for epoch in range(EPOCHS):
        start = time.time()

        if epoch < WARMUP_EPOCHS:
            warmup_lr = BASE_LR * (epoch + 1) / WARMUP_EPOCHS
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr

        model.train()
        total_loss = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]", mininterval=1.0)
        for (in_car_imgs, front_imgs, driver_idxs, vehicle_idxs, emotion_idxs, traffic_idxs), labels in train_bar:
            in_car_imgs = in_car_imgs.to(device)
            front_imgs = front_imgs.to(device)
            driver_idxs = driver_idxs.to(device)
            vehicle_idxs = vehicle_idxs.to(device)
            emotion_idxs = emotion_idxs.to(device)
            traffic_idxs = traffic_idxs.to(device)
            labels = labels.to(device)

            # Debug prints for training indices
            print("TRAIN: emotion_idx:", emotion_idxs.min().item(), emotion_idxs.max().item())
            print("TRAIN: traffic_idx:", traffic_idxs.min().item(), traffic_idxs.max().item())
            print("TRAIN: driver_idx:", driver_idxs.min().item(), driver_idxs.max().item())
            print("TRAIN: vehicle_idx:", vehicle_idxs.min().item(), vehicle_idxs.max().item())

            # Assertions for valid index ranges
            assert emotion_idxs.min() >= 0 and emotion_idxs.max() < 5, f"emotion_idx out of range: {emotion_idxs.min().item()} to {emotion_idxs.max().item()}"
            assert traffic_idxs.min() >= 0 and traffic_idxs.max() < 3, f"traffic_idx out of range: {traffic_idxs.min().item()} to {traffic_idxs.max().item()}"
            assert driver_idxs.min() >= 0 and driver_idxs.max() < 7, f"driver_idx out of range: {driver_idxs.min().item()} to {driver_idxs.max().item()}"
            assert vehicle_idxs.min() >= 0 and vehicle_idxs.max() < 5, f"vehicle_idx out of range: {vehicle_idxs.min().item()} to {vehicle_idxs.max().item()}"

            optimizer.zero_grad()
            outputs = model(in_car_imgs, front_imgs, emotion_idxs, traffic_idxs, driver_idxs, vehicle_idxs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        total_per_label = torch.zeros(len(MULTI_LABELS)).to(device)
        correct_per_label = torch.zeros(len(MULTI_LABELS)).to(device)
        y_true = []
        y_pred = []

        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]  ", mininterval=1.0)
        with torch.no_grad():
            for (in_car_imgs, front_imgs, driver_idxs, vehicle_idxs, emotion_idxs, traffic_idxs), labels in val_bar:
                in_car_imgs = in_car_imgs.to(device)
                front_imgs = front_imgs.to(device)
                driver_idxs = driver_idxs.to(device)
                vehicle_idxs = vehicle_idxs.to(device)
                emotion_idxs = emotion_idxs.to(device)
                traffic_idxs = traffic_idxs.to(device)
                labels = labels.to(device)

                # Debug prints for validation indices
                print("VAL: emotion_idx:", emotion_idxs.min().item(), emotion_idxs.max().item())
                print("VAL: traffic_idx:", traffic_idxs.min().item(), traffic_idxs.max().item())
                print("VAL: driver_idx:", driver_idxs.min().item(), driver_idxs.max().item())
                print("VAL: vehicle_idx:", vehicle_idxs.min().item(), vehicle_idxs.max().item())

                # Assertions for valid index ranges
                assert emotion_idxs.min() >= 0 and emotion_idxs.max() < 5, f"emotion_idx out of range: {emotion_idxs.min().item()} to {emotion_idxs.max().item()}"
                assert traffic_idxs.min() >= 0 and traffic_idxs.max() < 3, f"traffic_idx out of range: {traffic_idxs.min().item()} to {traffic_idxs.max().item()}"
                assert driver_idxs.min() >= 0 and driver_idxs.max() < 7, f"driver_idx out of range: {driver_idxs.min().item()} to {driver_idxs.max().item()}"
                assert vehicle_idxs.min() >= 0 and vehicle_idxs.max() < 5, f"vehicle_idx out of range: {vehicle_idxs.min().item()} to {vehicle_idxs.max().item()}"

                outputs = model(in_car_imgs, front_imgs, emotion_idxs, traffic_idxs, driver_idxs, vehicle_idxs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct_per_label += (preds == labels).sum(dim=0)
                total_per_label += labels.size(0)

                correct += (preds == labels).all(dim=1).sum().item()
                total += labels.size(0)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        val_loss /= len(val_loader)
        val_acc = 100 * correct / total
        scheduler.step(val_loss)

        acc_per_label = (correct_per_label / total_per_label * 100).tolist()
        label_acc_str = " | ".join([f"{label}: {acc:.2f}%" for label, acc in zip(MULTI_LABELS, acc_per_label)])

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc (All labels match): {val_acc:.2f}% | "
              f"\nPer-label Acc: {label_acc_str} | Time: {int((time.time()-start)//60)}:{int((time.time()-start)%60):02}")

        report = classification_report(y_true, y_pred, target_names=MULTI_LABELS, zero_division=0, output_dict=False)
        print(report)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)
            print(f"Model saved with improved validation accuracy: {val_acc:.2f}%")
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"Early stopping at epoch {epoch+1} — no improvement in {patience} epochs.")
                break

    print(f"> Training complete. Best validation accuracy: {best_val_acc:.2f}%")