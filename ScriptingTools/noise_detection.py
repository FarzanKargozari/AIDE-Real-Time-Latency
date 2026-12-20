import os, json
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torchvision.models import resnet18, ResNet18_Weights
import torchvision.transforms as transforms
from cleanlab.filter import find_label_issues

def main():
    DATASET_PATH = "AIDE_dataset"
    ANNOTATION_DIR = os.path.join(DATASET_PATH, "annotation")
    EMOTION_LABELS = ['Anxiety', 'Peace', 'Weariness', 'Happiness', 'Anger']
    DRIVER_ACTION_LABEL = ["Smoking", "Making Phone", "Looking Around", "Normal Driving", "Talking", "Body Movement", "Dozing Off"]
    TRAFFIC_LABELS = ["Traffic Jam", "Waiting", "Smooth Traffic"]
    VECHICLE_ACTION_LABELS = ["Parking", "Turning", "Backward Moving", "Changing Lane", "Forward Moving"]
    MULTI_LABELS = ["Driving Assist", "Enhance Breakreadiness", "Recommend Rest", "Reduce Cognitive Load"]

    resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
    resnet = torch.nn.Sequential(*list(resnet.children())[:-1])
    resnet.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    features, labels, paths = [], [], []

    for file in tqdm(os.listdir(ANNOTATION_DIR), desc="🔄 Loading dataset"):
        if not file.endswith(".json"):
            continue

        folder_id = file.replace(".json", "")
        incar_img_path = os.path.join(DATASET_PATH, folder_id, "incarframes", "0.jpg")
        front_img_path = os.path.join(DATASET_PATH, folder_id, "frontframes", "0.jpg")

        try:
            with open(os.path.join(ANNOTATION_DIR, file)) as f:
                data = json.load(f)

            emotion = EMOTION_LABELS.index(data["emotion_label"].title())
            driver = DRIVER_ACTION_LABEL.index(data["driver_behavior_label"].title())
            traffic = TRAFFIC_LABELS.index(data["scene_centric_context_label"].title())
            vehicle = VECHICLE_ACTION_LABELS.index(data["vehicle_based_context_label"].title())
            input_indices = [emotion, driver, traffic, vehicle]

            incar_tensor = transform(Image.open(incar_img_path).convert("RGB")).unsqueeze(0)
            front_tensor = transform(Image.open(front_img_path).convert("RGB")).unsqueeze(0)

            with torch.no_grad():
                incar_feat = resnet(incar_tensor).view(-1).numpy()
                front_feat = resnet(front_tensor).view(-1).numpy()

            full_vector = np.concatenate([input_indices, incar_feat, front_feat])
            features.append(full_vector)

            multi = data.get("multi_label_manual", [])
            label_vector = [int(l in multi) for l in MULTI_LABELS]
            labels.append(label_vector)
            paths.append(folder_id)

        except Exception as e:
            print(f"Skipped {folder_id}: {e}")

    features = np.array(features)
    labels = np.array(labels)

    # Normalize + Reduce
    features_scaled = StandardScaler().fit_transform(features)
    features_reduced = PCA(n_components=64).fit_transform(features_scaled)

    all_suspects = {}
    combined_suspect_ids = set()

    for label_idx, label_name in enumerate(MULTI_LABELS):
        print(f"\n🔍 Analyzing: {label_name}")
        y = labels[:, label_idx]
        clf = LogisticRegression(max_iter=1000)
        clf.fit(features_reduced, y)
        pred_probs = clf.predict_proba(features_reduced)

        issue_indices = find_label_issues(
            labels=y.tolist(),
            pred_probs=pred_probs,
            return_indices_ranked_by="self_confidence"
        )

        suspects = [paths[i] for i in issue_indices]
        all_suspects[label_name] = suspects
        combined_suspect_ids.update(suspects)

        print(f" -> {len(suspects)} suspected issues")
        for s in suspects:
            print(" -", s)

    # Save per-label
    with open("data/per_label_suspected_issues.json", "w") as f:
        json.dump(all_suspects, f, indent=2)

    # Save combined
    sorted_combined = sorted(combined_suspect_ids, key=lambda x: int(x))
    with open("data/combined_suspected_folders.json", "w") as f:
        json.dump(sorted_combined, f, indent=2)

    print(f"\n> Saved per-label issues to: data/per_label_suspected_issues.json")
    print(f"> Saved combined list to:     data/combined_suspected_folders.json")
    print("> You need to manually review the following folders:\n")
    for folder in sorted_combined:
        print("-", folder)

if __name__ == "__main__":
    main()
