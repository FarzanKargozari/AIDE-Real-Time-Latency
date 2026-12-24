"""The four perception models, with the same preprocessing that they were trained with.

Emotion and traffic models were trained on images scaled to [-1, 1]. The driver, vehicle and
fusion models were trained on images scaled to [0, 1].
"""
import os

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet34
from torchvision.models.video import r3d_18

CLASSES = {"emotion": 5, "traffic": 3, "driver_action": 7, "vehicle_action": 5}

# "original": the first checkpoints. "val": trained by the current scripts, selected on validation.csv.
CHECKPOINTS = {
    "original": {
        "emotion": "emotion_model_resnet34_v1.pth",
        "traffic": "traffic_model_resnet34_v1.pth",
        "driver_action": "driver_action_r3d18_4fr.pth",
        "vehicle_action": "vehicle_action_r3d18_4fr.pth",
    },
    "val": {
        "emotion": "emotion_model_resnet34_val.pth",
        "traffic": "traffic_model_resnet34_val.pth",
        "driver_action": "driver_action_r3d18_4fr_val.pth",
        "vehicle_action": "vehicle_action_r3d18_4fr_val.pth",
    },
}

NUM_FRAMES = 4
FRAMES_PER_CLIP = 44

_symmetric = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
])


def to_symmetric(rgb):
    """RGB array to a [-1, 1] tensor, as in the emotion and traffic training scripts."""
    return _symmetric(Image.fromarray(rgb))


def to_unit(rgb):
    """RGB array to a [0, 1] tensor, as in Base_dataset when no transform is given."""
    return torch.from_numpy(cv2.resize(rgb, (224, 224))).permute(2, 0, 1).float() / 255.0


def read_rgb(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Missing frame: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def clip_frame_indices():
    return torch.linspace(0, FRAMES_PER_CLIP - 1, NUM_FRAMES).long().tolist()


def read_clip(clip_dir):
    """Read only the frames that the models use, for both cameras."""
    return {
        view: [read_rgb(os.path.join(clip_dir, view, f"{i}.jpg")) for i in clip_frame_indices()]
        for view in ("incarframes", "frontframes")
    }


def preprocess(clip):
    """Build one input per model, with a batch dimension of 1."""
    incar, front = clip["incarframes"], clip["frontframes"]
    return {
        "emotion": to_symmetric(incar[0]).unsqueeze(0),
        "traffic": to_symmetric(front[0]).unsqueeze(0),
        "driver_action": torch.stack([to_unit(f) for f in incar], dim=1).unsqueeze(0),
        "vehicle_action": torch.stack([to_unit(f) for f in front], dim=1).unsqueeze(0),
        "fusion_incar": to_unit(incar[0]).unsqueeze(0),
        "fusion_front": to_unit(front[0]).unsqueeze(0),
    }


def build(task):
    model = resnet34(weights=None) if task in ("emotion", "traffic") else r3d_18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, CLASSES[task])
    return model


def load_all(device, checkpoints="original", folder="Saved_Models"):
    models = {}
    for task, filename in CHECKPOINTS[checkpoints].items():
        model = build(task)
        model.load_state_dict(torch.load(os.path.join(folder, filename), map_location=device))
        models[task] = model.to(device).eval()
    return models


@torch.no_grad()
def predict(models, inputs, device):
    """Return class probabilities for each task."""
    return {
        task: torch.softmax(model(inputs[task].to(device)), dim=1)[0].cpu()
        for task, model in models.items()
    }
