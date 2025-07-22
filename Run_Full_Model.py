import torch
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
from tqdm import tqdm
import numpy as np

from Models.FullClassifierModel import AllClassifier_V2
from torchvision import transforms
from torchvision.models import resnet34
from torchvision.models.video import r3d_18
from torchvision.models import ResNet34_Weights
from torchvision.models.video import R3D_18_Weights

class_names = {
    "emotion": ['Anxiety', 'Peace', 'Weariness', 'Happiness', 'Anger'],
    "traffic": ["Traffic Jam", "Waiting", "Smooth Traffic"],
    "driver_action": ["Smoking", "Making Phone", "Looking Around", "Normal Driving", "Talking", "Body Movement", "Dozing Off"],
    "vehicle_action": ["Parking", "Turning", "Backward Moving", "Changing Lane", "Forward Moving"]
}

device = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps") if torch.backends.mps.is_available() else
    torch.device("cpu")
)

# TorchScript wrapper
def load_model(model, path):
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    model = model.to(device)
    # return torch.jit.script(model)
    return model

# Load models
emotion_model = resnet34(weights=ResNet34_Weights.DEFAULT)
emotion_model.fc = torch.nn.Linear(emotion_model.fc.in_features, 5)
emotion_model = load_model(emotion_model, "Saved_Models/emotion_model_resnet34_v1.pth")

traffic_model = resnet34(weights=ResNet34_Weights.DEFAULT)
traffic_model.fc = torch.nn.Linear(traffic_model.fc.in_features, 3)
traffic_model = load_model(traffic_model, "Saved_Models/traffic_model_resnet34_v1.pth")

driver_model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
driver_model.fc = torch.nn.Linear(driver_model.fc.in_features, 7)
driver_model = load_model(driver_model, "Saved_Models/driver_action_r3d18_4fr.pth")

vehicle_model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1)
vehicle_model.fc = torch.nn.Linear(vehicle_model.fc.in_features, 5)
vehicle_model = load_model(vehicle_model, "Saved_Models/vehicle_action_r3d18_4fr.pth")

final_model = AllClassifier_V2(5, 3, 7, 5)
final_model = load_model(final_model, "Saved_Models/full_input_model_v3.pth")

# Transform using Torch only (no PIL)
def img_transform_cv2(img_np):
    img_resized = cv2.resize(img_np, (224, 224))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = torch.tensor(img_rgb).float().permute(2, 0, 1) / 255.0
    return (img_tensor - 0.5) / 0.5  # Normalize to mean=0, std=1

def load_frames_cv2(folder_path):
    frames = []
    for i in range(44):
        path = os.path.join(folder_path, f"{i}.jpg")
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Missing frame: {path}")
        frames.append(img_transform_cv2(img))
    return torch.stack(frames)

def make_3d_input(frames, num_frames=4):
    idx = torch.linspace(0, len(frames)-1, num_frames).long()
    selected = frames[idx]
    return selected.permute(1, 0, 2, 3)

def predict_from_tensors(incar_frames, front_frames):
    def run_emotion():
        with torch.no_grad():
            return torch.argmax(emotion_model(incar_frames[0].unsqueeze(0).to(device)), dim=1)

    def run_traffic():
        with torch.no_grad():
            return torch.argmax(traffic_model(front_frames[0].unsqueeze(0).to(device)), dim=1)

    def run_driver():
        with torch.no_grad():
            return torch.argmax(driver_model(make_3d_input(incar_frames).unsqueeze(0).to(device)), dim=1)

    def run_vehicle():
        with torch.no_grad():
            return torch.argmax(vehicle_model(make_3d_input(front_frames).unsqueeze(0).to(device)), dim=1)

    with ThreadPoolExecutor() as executor:
        f1 = executor.submit(run_emotion)
        f2 = executor.submit(run_traffic)
        f3 = executor.submit(run_driver)
        f4 = executor.submit(run_vehicle)
        emotion_idx = f1.result()
        traffic_idx = f2.result()
        driver_idx = f3.result()
        vehicle_idx = f4.result()

    with torch.no_grad():
        final_out = final_model(
            incar_frames.mean(dim=0).unsqueeze(0).to(device),
            front_frames.mean(dim=0).unsqueeze(0).to(device),
            emotion_idx.to(device),
            traffic_idx.to(device),
            driver_idx.to(device),
            vehicle_idx.to(device)
        )
        multi_label_pred = (torch.sigmoid(final_out) > 0.5).int().squeeze().tolist()

    return {
        "Emotion": class_names["emotion"][emotion_idx.item()],
        "Traffic": class_names["traffic"][traffic_idx.item()],
        "Driver Action": class_names["driver_action"][driver_idx.item()],
        "Vehicle Action": class_names["vehicle_action"][vehicle_idx.item()],
        "Final Labels": {
            "Driving Assist": bool(multi_label_pred[0]),
            "Enhance Breakreadiness": bool(multi_label_pred[1]),
            "Recommend Rest": bool(multi_label_pred[2]),
            "Reduce Cognitive Load": bool(multi_label_pred[3]),
        }
    }

if __name__ == "__main__":
    times = []
    for i in tqdm(range(1, 101), desc="Processing folders"):
        folder_id = f"{i:04d}"
        incar_path = os.path.join("AIDE_Dataset", folder_id, "incarframes")
        front_path = os.path.join("AIDE_Dataset", folder_id, "frontframes")

        try:
            incar_frames = load_frames_cv2(incar_path)
            front_frames = load_frames_cv2(front_path)

            start_time = time.time()
            predict_from_tensors(incar_frames, front_frames)
            elapsed = (time.time() - start_time) * 1000
            times.append(elapsed)
            # tqdm.write(f"{folder_id}  {elapsed:.2f} ms")
        except Exception as e:
            # tqdm.write(f"{folder_id}  {str(e)}")
            pass

    if times:
        print("\nInference Time Summary:")
        print(f"Total tested: {len(times)}")
        stats_times = times[1:] if len(times) > 1 else times
        print(f"Min time: {min(stats_times):.2f} ms")
        print(f"Max time: {max(stats_times):.2f} ms")
        print(f"Avg time: {sum(stats_times)/len(stats_times):.2f} ms")
    else:
        print("No valid folders were processed.")