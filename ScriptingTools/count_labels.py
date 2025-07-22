import os
import json
from collections import Counter

AIDE_ANNOTATION_DIR = "AIDE_dataset/annotation"

MULTI_LABEL_CATEGORIES = [
    "Driving Assist",
    "Enhance Breakreadiness",
    "Recommend Rest",
    "Reduce Cognitive Load"
]

def count_labels(annotation_dir, task):
    counter = Counter()
    total_files = 0

    for root, _, files in os.walk(annotation_dir):
        for file in files:
            if not file.endswith(".json"):
                continue

            json_path = os.path.join(root, file)
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)

                if task == "multi_classification":
                    labels = data.get("multi_label_manual", [])
                    for label in labels:
                        counter[label] += 1

                elif task == "emotion":
                    label = data.get("emotion_label", None)
                    if label:
                        counter[label] += 1

                elif task == "traffic":
                    label = data.get("scene_centric_context_label", None)
                    if label:
                        counter[label] += 1

                elif task == "driver_action":
                    label = data.get("driver_behavior_label", None)
                    if label:
                        counter[label] += 1

                elif task == "vehicle_action":
                    label = data.get("vehicle_based_context_label", None)
                    if label:
                        counter[label] += 1

                total_files += 1

            except Exception as e:
                print(f"[ERROR] Skipping {json_path} due to error: {e}")

    print(f"\nProcessed {total_files} files.")
    print(f"{task.replace('_', ' ').title()} label counts:")
    for label, count in counter.items():
        print(f"'{label}': {count}")

if __name__ == "__main__":
    print("Choose a label type to count:")
    print("1. emotion")
    print("2. traffic")
    print("3. driver_action")
    print("4. vehicle_action")
    print("5. multi_classification")

    choice = input("Enter number (1–5): ").strip()
    mapping = {
        "1": "emotion",
        "2": "traffic",
        "3": "driver_action",
        "4": "vehicle_action",
        "5": "multi_classification"
    }

    task = mapping.get(choice)
    if task:
        count_labels(AIDE_ANNOTATION_DIR, task)
    else:
        print("Invalid choice.")
