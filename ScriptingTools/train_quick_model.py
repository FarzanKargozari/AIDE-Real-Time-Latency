import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from collections import Counter

BASE_PATH = "AIDE_dataset"
ANNOTATION_PATH = os.path.join(BASE_PATH, "annotation")
MAX_FOLDER = 1000  # UPDATED to use first 1000 folders
BATCH_SIZE = 8
EPOCHS = 10000
LEARNING_RATE = 1e-3
MODEL_PATH = "data/quick_model.pt"

EMOTIONS = ['Anxiety', 'Peace', 'Weariness', 'Happiness', 'Anger']
TRAFFIC = ['Traffic Jam', 'Waiting', 'Smooth Traffic']
DRIVER_ACTION = ["Smoking", "Making Phone", "Looking Around", "Normal Driving", "Talking", "Body Movement", "Dozing Off"]
VEHICLE_ACTION = ["Parking", "Turning", "Backward Moving", "Changing Lane", "Forward Moving"]
OUTPUT_LABELS = ['Driving Assist', 'Enhance Breakreadiness', 'Recommend Rest', 'Reduce Cognitive Load']

def encode_input(data):
    vec = []
    vec += [int(data['emotion_label'] == e) for e in EMOTIONS]
    vec += [int(data['scene_centric_context_label'] == t) for t in TRAFFIC]
    vec += [int(data['driver_behavior_label'] == d) for d in DRIVER_ACTION]
    vec += [int(data['vehicle_based_context_label'] == v) for v in VEHICLE_ACTION]
    return vec

class AIDEDataset(Dataset):
    def __init__(self):
        self.samples = []
        self.mlb = MultiLabelBinarizer(classes=OUTPUT_LABELS)
        self.mlb.fit([OUTPUT_LABELS])

        for i in range(1, MAX_FOLDER + 1):
            fname = f"{i:04d}.json"
            path = os.path.join(ANNOTATION_PATH, fname)
            if not os.path.exists(path):
                continue
            with open(path) as f:
                data = json.load(f)
            if 'multi_label_manual' not in data:
                continue
            x = encode_input(data)
            y = self.mlb.transform([data['multi_label_manual']])[0]
            self.samples.append((torch.tensor(x, dtype=torch.float32),
                                 torch.tensor(y, dtype=torch.float32)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
            nn.Sigmoid()
        )
        self.net.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

def evaluate(model, loader):
    model.eval()
    correct = torch.zeros(4)
    total = torch.zeros(4)
    with torch.no_grad():
        for x, y in loader:
            preds = model(x)
            predicted = (preds > 0.5).float()
            correct += (predicted == y).sum(dim=0)
            total += torch.tensor([y.shape[0]] * 4)
    acc_per_class = correct / total
    for i, label in enumerate(OUTPUT_LABELS):
        print(f"{label}: {acc_per_class[i].item():.4f}")
    return acc_per_class.mean().item()

if __name__ == "__main__":
    dataset = AIDEDataset()
    train_data, val_data = train_test_split(dataset, test_size=0.2, random_state=42)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

    label_counts = Counter()
    for _, y in dataset:
        for i, label in enumerate(y):
            if label == 1:
                label_counts[OUTPUT_LABELS[i]] += 1

    print(label_counts)
    total_labels = sum(label_counts.values())
    weights = [total_labels / label_counts[label] if label_counts[label] > 0 else 0 for label in OUTPUT_LABELS]
    class_weights = torch.tensor(weights, dtype=torch.float32)

    model = SimpleClassifier(input_dim=20, output_dim=4)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH))
        print("📥 Model loaded from file for continued training.")
    else:
        print("🚀 No saved model found. Starting from scratch.")

    loss_fn = nn.BCELoss(reduction='none')
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            preds = model(x)
            loss = loss_fn(preds, y)
            weighted_loss = (loss * class_weights).mean()
            weighted_loss.backward()
            optimizer.step()
            total_loss += weighted_loss.item()
        
        if (epoch + 1) % 100 == 0:
            acc = evaluate(model, val_loader)
            print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss:.4f}, Val Acc: {acc:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print("> Model saved after training.")