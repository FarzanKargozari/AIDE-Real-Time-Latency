import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
from torchvision import transforms
from torchvision.models import resnet34, ResNet34_Weights
# from torchvision.models import resnet18, ResNet18_Weights
import time
from tqdm import tqdm

from Dataset_Loaders.AIDEUnified_Dataset import AIDEUnifiedDataset

if __name__ == "__main__":
    # Making model configs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "emotion_model_resnet34_val.pth"
    os.makedirs("Saved_Models", exist_ok=True)
    model_path = os.path.join("Saved_Models", model_name)

    # Using model efficentnet_b0
    # model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model = resnet34(weights=ResNet34_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 5)
    model = model.to(device)

    print("> Model is on:", next(model.parameters()).device)

    # Retrieving already trained model with same name if it exists
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"> Loaded existing model from {model_path}")
    else:
        print(f"> No model found at {model_path}, starting new training...")

    # Getting the class distribution
    with open("data/label_distribution.json") as f:
        label_dist = json.load(f)["emotion"]

    # With the distribution I adjust the loss weights accordingly
    total = sum(label_dist.values())
    weights = torch.tensor([total / label_dist[str(i)] for i in range(5)], dtype=torch.float32).to(device)

    # Added label something as well to help with the drasstic diffence in class distribution
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    BASE_LR = 1e-4
    WARMUP_EPOCHS = 5

    optimizer = optim.AdamW(model.parameters(), lr=BASE_LR * 0.1, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

    # Making each frame more unique to insure it doesnt memorize data but instead patterns
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])

    train_dataset = AIDEUnifiedDataset("data/training.csv", task="emotion", transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)

    val_dataset = AIDEUnifiedDataset("data/validation.csv", task="emotion", transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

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
        for images, labels in train_bar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1} [val]", mininterval=1.0)
        with torch.no_grad():
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = 100 * correct / total
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Time: {int((time.time()-start)//60)}:{int((time.time()-start)%60):02}")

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