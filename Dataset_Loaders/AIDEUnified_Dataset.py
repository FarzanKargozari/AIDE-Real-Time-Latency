from .Base_dataset import BaseDataset
import json
import os
import torch

# Label sets
EMOTION_LABELS = ['Anxiety', 'Peace', 'Weariness', 'Happiness', 'Anger']
DRIVER_ACTION_LABEL = ["Smoking", "Making Phone", "Looking Around", "Normal Driving", "Talking", "Body Movement", "Dozing Off"]
TRAFFIC_LABELS = ["Traffic Jam", "Waiting", "Smooth Traffic"]
VECHICLE_ACTION_LABELS = ["Parking", "Turning", "Backward Moving", "Changing Lane", "Forward Moving"]

class AIDEUnifiedDataset(BaseDataset):
    FRAMES_PER_SAMPLE = 44

    def __init__(self, csv_file, task, transform=None, scale_by_frames=True, skip_json_path=None, num_frames=None):
        super().__init__(csv_file, transform=transform)
        self.task = task.lower()
        self.scale_by_frames = scale_by_frames
        self.num_frames = num_frames if num_frames is not None else self.FRAMES_PER_SAMPLE

        if skip_json_path and os.path.exists(skip_json_path):
            with open(skip_json_path) as f:
                self.skip_ids = set(json.load(f))
            print(f"[INFO] Loaded {len(self.skip_ids)} folder IDs to skip.")
        else:
            self.skip_ids = set()

        valid_rows = []
        for i in range(len(self.paths)):
            _, label_path = self.paths.iloc[i]
            folder_id = os.path.splitext(os.path.basename(label_path))[0]
            if folder_id in self.skip_ids:
                continue
            try:
                with open(label_path) as f:
                    label_json = json.load(f)
                if (
                    label_json["emotion_label"].title().strip() in EMOTION_LABELS and
                    label_json["scene_centric_context_label"].title().strip() in TRAFFIC_LABELS and
                    label_json["driver_behavior_label"].title().strip() in DRIVER_ACTION_LABEL and
                    label_json["vehicle_based_context_label"].title().strip() in VECHICLE_ACTION_LABELS
                ):
                    valid_rows.append(i)
            except Exception:
                continue

        print(f"[INFO] Filtered valid rows: {len(valid_rows)} / {len(self.paths)}")
        self.paths = self.paths.iloc[valid_rows].reset_index(drop=True)

    def __len__(self):
        return len(self.paths) * self.FRAMES_PER_SAMPLE if self.scale_by_frames else len(self.paths)

    def _validate_label(self, label_str, label_list, label_type, folder_id):
        if not isinstance(label_str, str):
            raise ValueError(f"[{folder_id}] Invalid {label_type} label: Expected string, got {type(label_str)} — {label_str}")
        
        cleaned = label_str.strip().title()
        
        if cleaned not in label_list:
            raise ValueError(f"[{folder_id}] Invalid {label_type} label: '{cleaned}' not in {label_list}")
        
        index = label_list.index(cleaned)

        if index >= len(label_list):
            raise ValueError(f"[{folder_id}] {label_type} index out of bounds: {index}")
        
        return index


    def __getitem__(self, idx):
        folder_idx = idx // self.FRAMES_PER_SAMPLE if self.scale_by_frames else idx
        frame_idx = idx % self.FRAMES_PER_SAMPLE if self.scale_by_frames else 0

        _, label_path = self.paths.iloc[folder_idx]
        folder_id = os.path.splitext(os.path.basename(label_path))[0]

        if folder_id in self.skip_ids:
            raise ValueError(f"Skipped folder {folder_id} due to Cleanlab filtering.")

        if self.task in ["driver_action", "vehicle_action"]:
            frame_indices = torch.linspace(0, self.FRAMES_PER_SAMPLE - 1, self.num_frames).long()
            incar_frames, front_frames = [], []
            for i in frame_indices:
                incar_tensor, front_tensor = super().__getitem__(folder_idx, i.item())
                incar_frames.append(incar_tensor)
                front_frames.append(front_tensor)
            incar_tensor = torch.stack(incar_frames).permute(1, 0, 2, 3)  # [T, C, H, W] -> [C, T, H, W]
            front_tensor = torch.stack(front_frames).permute(1, 0, 2, 3)
        else:
            incar_tensor, front_tensor = super().__getitem__(folder_idx, frame_idx)


        label_json = json.load(open(label_path))

        if self.task == "all":
            driver_action = self._validate_label(label_json["driver_behavior_label"], DRIVER_ACTION_LABEL, "driver_behavior", folder_id)
            vehicle_action = self._validate_label(label_json["vehicle_based_context_label"], VECHICLE_ACTION_LABELS, "vehicle_action", folder_id)
            emotion = self._validate_label(label_json["emotion_label"], EMOTION_LABELS, "emotion", folder_id)
            traffic = self._validate_label(label_json["scene_centric_context_label"], TRAFFIC_LABELS, "traffic", folder_id)
            multi_labels = label_json.get("multi_label_manual", [])
            label_tensor = torch.tensor(
                [int(label in multi_labels) for label in ["Driving Assist", "Enhance Breakreadiness", "Recommend Rest", "Reduce Cognitive Load"]],
                dtype=torch.float32
            )
            return (
                incar_tensor, front_tensor,
                torch.tensor(emotion),
                torch.tensor(traffic),
                torch.tensor(driver_action),
                torch.tensor(vehicle_action)
            ), label_tensor

        elif self.task == "semi":
            emotion = self._validate_label(label_json["emotion_label"], EMOTION_LABELS, "emotion", folder_id)
            traffic = self._validate_label(label_json["scene_centric_context_label"], TRAFFIC_LABELS, "traffic", folder_id)
            multi_labels = label_json.get("multi_label_manual", [])
            label_tensor = torch.tensor(
                [int(label in multi_labels) for label in ["Driving Assist", "Enhance Breakreadiness", "Recommend Rest", "Reduce Cognitive Load"]],
                dtype=torch.float32
            )
            return (torch.tensor(emotion), torch.tensor(traffic)), label_tensor

        elif self.task == "semi_v2":
            emotion = self._validate_label(label_json["emotion_label"], EMOTION_LABELS, "emotion", folder_id)
            traffic = self._validate_label(label_json["scene_centric_context_label"], TRAFFIC_LABELS, "traffic", folder_id)
            multi_labels = label_json.get("multi_label_manual", [])
            label_tensor = torch.tensor(
                [int(label in multi_labels) for label in ["Driving Assist", "Enhance Breakreadiness", "Recommend Rest", "Reduce Cognitive Load"]],
                dtype=torch.float32
            )
            return (incar_tensor, front_tensor, torch.tensor(emotion), torch.tensor(traffic)), label_tensor

        elif self.task == "emotion":
            label = self._validate_label(label_json["emotion_label"], EMOTION_LABELS, "emotion", folder_id)
            return incar_tensor, label

        elif self.task == "driver_action":
            label = self._validate_label(label_json["driver_behavior_label"], DRIVER_ACTION_LABEL, "driver_behavior", folder_id)
            return incar_tensor, label

        elif self.task == "vehicle_action":
            label = self._validate_label(label_json["vehicle_based_context_label"], VECHICLE_ACTION_LABELS, "vehicle_action", folder_id)
            return front_tensor, label

        elif self.task == "traffic":
            label = self._validate_label(label_json["scene_centric_context_label"], TRAFFIC_LABELS, "traffic", folder_id)
            return front_tensor, label

        else:
            raise ValueError("Unknown task: " + self.task)