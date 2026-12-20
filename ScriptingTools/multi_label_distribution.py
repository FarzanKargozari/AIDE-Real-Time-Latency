import json
import pandas as pd
from tqdm import tqdm

label_names = ["Driving Assist", "Enhance Breakreadiness", "Recommend Rest", "Reduce Cognitive Load"]
pos_counts = [0] * len(label_names)
total = 0

csv_file = "data/training.csv"
df = pd.read_csv(csv_file)

print(f"> Counting labels in {csv_file}")
for _, row in tqdm(df.iterrows(), total=len(df), desc=csv_file, mininterval=1.0):
    _, label_path = row
    with open(label_path) as f:
        data = json.load(f)
    multi = data.get("multi_label_manual", [])
    total += 1
    for i, label in enumerate(label_names):
        if label in multi:
            pos_counts[i] += 1

# Prepare result dictionary
distribution = {
    "total_samples": total,
    "label_names": label_names,
    "positive_counts": dict(zip(label_names, pos_counts)),
    "positive_weights": {
        label: (total - count) / count if count > 0 else 0.0
        for label, count in zip(label_names, pos_counts)
    }
}

# Save to JSON
with open("data/multi_label_distribution_manual.json", "w") as f:
    json.dump(distribution, f, indent=2)

print("\nDistribution saved to data/multi_label_distribution_manual.json")
