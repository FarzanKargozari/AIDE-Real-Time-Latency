import pandas as pd
import json
import os
from tqdm import tqdm

def should_drive_assist(emotion, action):
    return emotion in ["Anxiety", "Weariness", "Anger"] or \
           action in ["Making Phone", "Looking Around", "Dozing Off", "Body Movement"]

def should_enhance_brake(traffic, obj_close, vehicle_action, traffic_crowded):
    return traffic in ["Traffic Jam", "Waiting"] or obj_close or \
           (vehicle_action in ["Turning", "Backward Moving"] and traffic_crowded)

def should_recommend_rest(emotion, action):
    return emotion == "Weariness" or \
           action == "Dozing Off" or \
           (emotion in ["Weariness", "Anxiety", "Anger"] and
            action == "Talking" and
            any(a in action for a in ["Looking Around", "Body Movement"]))

def should_reduce_cognitive_load(emotion, action, traffic):
    return emotion in ["Anxiety", "Anger", "Weariness"] and \
           action in ["Talking", "Body Movement"] and \
           traffic in ["Traffic Jam", "Waiting"]

def apply_labels(annotation):
    emotion = annotation.get("emotion_label", "").title()
    action = annotation.get("driver_behavior_label", "").title()
    traffic = annotation.get("scene_centric_context_label", "").title()
    vehicle_action = annotation.get("vehicle_based_context_label", "").title()

    obj_close = False
    traffic_crowded = False

    labels = []
    if should_drive_assist(emotion, action):
        labels.append("Driving Assist")
    if should_enhance_brake(traffic, obj_close, vehicle_action, traffic_crowded):
        labels.append("Enhance Breakreadiness")
    if should_recommend_rest(emotion, action):
        labels.append("Recommend Rest")
    if should_reduce_cognitive_load(emotion, action, traffic):
        labels.append("Reduce Cognitive Load")

    annotation["multi_labels"] = labels
    return annotation

def label_csv(csv_path):
    df = pd.read_csv(csv_path)
    updated_count = 0

    print(f"Labeling: {csv_path}")
    for _, row in tqdm(df.iterrows(), total=len(df), desc=os.path.basename(csv_path), mininterval=1.0):
        _, label_path = row
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                annotation = json.load(f)

            updated_annotation = apply_labels(annotation)

            with open(label_path, 'w') as f:
                json.dump(updated_annotation, f, indent=2)

            updated_count += 1

    print(f"[{csv_path}] Updated {updated_count} annotation files.\n")
    return updated_count

if __name__ == "__main__":
    csv_files = ["data/training.csv", "data/validation.csv", "data/testing.csv"]

    for csv_file in csv_files:
        if os.path.exists(csv_file):
            label_csv(csv_file)
        else:
            print(f"[SKIPPED] File not found: {csv_file}")