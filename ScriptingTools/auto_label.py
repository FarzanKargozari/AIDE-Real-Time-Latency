import os
import json
import torch
from torch.nn import Sigmoid
from collections import defaultdict
from ScriptingTools.train_quick_model import SimpleClassifier
import sys

print("✅ Running auto_label.py")

# Load model and set to eval mode
model = SimpleClassifier(input_dim=20, output_dim=4)
model.load_state_dict(torch.load("data/quick_model.pt"))
model.eval()

# Thresholds
HIGH_CONF = 0.8
LOW_CONF = 0.2

# Load label mappings
OUTPUT_LABELS = ['Driving Assist', 'Enhance Breakreadiness', 'Recommend Rest', 'Reduce Cognitive Load']
EMOTIONS = ['Anxiety', 'Peace', 'Weariness', 'Happiness', 'Anger']
TRAFFIC = ['Traffic Jam', 'Waiting', 'Smooth Traffic']
DRIVER_ACTION = ["Smoking", "Making Phone", "Looking Around", "Normal Driving", "Talking", "Body Movement", "Dozing Off"]
VEHICLE_ACTION = ["Parking", "Turning", "Backward Moving", "Changing Lane", "Forward Moving"]

def encode_input(data):
    vec = []
    vec += [int(data['emotion_label'] == e) for e in EMOTIONS]
    vec += [int(data['scene_centric_context_label'] == t) for t in TRAFFIC]
    vec += [int(data['driver_behavior_label'] == d) for d in DRIVER_ACTION]
    vec += [int(data['vehicle_based_context_label'] == v) for v in VEHICLE_ACTION]
    return vec

ANNOTATION_PATH = "AIDE_dataset/annotation"
auto_labeled = {}
manual_review = []

# Updated range: 1001 to 3062
for i in range(1001, 3063):
    file = os.path.join(ANNOTATION_PATH, f"{i:04d}.json")
    if not os.path.exists(file):
        continue

    with open(file) as f:
        data = json.load(f)
    
    x = torch.tensor(encode_input(data), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        preds = model(x).squeeze().tolist()

    # Check if all are confident predictions
    confident = True
    final_labels = []
    for p, label in zip(preds, OUTPUT_LABELS):
        if LOW_CONF <= p <= HIGH_CONF:
            confident = False
            break
        if p >= HIGH_CONF:
            final_labels.append(label)

    if confident:
        auto_labeled[f"{i:04d}"] = final_labels
        data['multi_label_manual'] = final_labels
        with open(file, 'w') as f:
            json.dump(data, f, indent=2)
    else:
        manual_review.append(f"{i:04d}")

# Save logs
with open("data/auto_labeled.json", "w") as f:
    json.dump(auto_labeled, f, indent=2)

with open("manual_review.json", "w") as f:
    json.dump(manual_review, f, indent=2)

print(f"Auto-labeled: {len(auto_labeled)}")
print(f"Manual review needed: {len(manual_review)}")
