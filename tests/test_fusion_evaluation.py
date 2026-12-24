"""Checks on a small made-up dataset with random weights. No AIDE data is needed."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import Evaluate_Fusion as ev  # noqa: E402
from Dataset_Loaders.AIDEUnified_Dataset import AIDEUnifiedDataset  # noqa: E402
from Models import perception  # noqa: E402
from Models.FullClassifierModel import AllClassifier_V2  # noqa: E402

PREDICTED = {"driver_action": 6, "vehicle_action": 2, "emotion": 4, "traffic": 1}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AIDE_ROOT", raising=False)
    os.makedirs("data")
    os.makedirs("AIDE_dataset/annotation")  # the split files say AIDE_Dataset
    clips, number = {}, 0
    for split, size in {"training": 6, "validation": 3, "testing": 4}.items():
        rows = ["0,1"]
        for _ in range(size):
            number += 1
            clip = f"{number:04d}"
            for view in ("incarframes", "frontframes"):
                os.makedirs(f"AIDE_dataset/{clip}/{view}")
                for i in range(44):
                    cv2.imwrite(f"AIDE_dataset/{clip}/{view}/{i}.jpg", np.full((16, 16, 3), i * 5, np.uint8))
            with open(f"AIDE_dataset/annotation/{clip}.json", "w") as f:
                json.dump({"emotion_label": "Peace", "driver_behavior_label": "Talking",
                           "scene_centric_context_label": "Smooth Traffic",
                           "vehicle_based_context_label": "Parking",
                           "multi_label_manual": ["Driving Assist"]}, f)
            clips[clip] = {task: {"index": i} for task, i in PREDICTED.items()}
            rows.append(f"AIDE_Dataset/{clip}/,AIDE_Dataset/annotation/{clip}.json")
        Path(f"data/{split}.csv").write_text("\n".join(rows))
    Path("data/perception_predictions.json").write_text(json.dumps({"clips": clips}))
    Path("data/auto_labeled.json").write_text(json.dumps({"0010": []}))
    Path("data/combined_suspected_folders.json").write_text(json.dumps(["0011"]))
    return tmp_path


def inputs_of(**kwargs):
    (_, _, emotion, traffic, driver, vehicle), _ = AIDEUnifiedDataset(
        "data/testing.csv", task="all", scale_by_frames=False, **kwargs)[0]
    return [int(x) for x in (driver, vehicle, emotion, traffic)]


def test_fusion_inputs_come_from_the_chosen_source(workspace):
    assert inputs_of() == [4, 0, 1, 2]
    assert inputs_of(input_source="predictions") == [6, 2, 4, 1]


def test_training_unpacks_inputs_in_dataset_order():
    script = (ROOT / "Training/AllModel_Training.py").read_text()
    order = "(in_car_imgs, front_imgs, emotion_idxs, traffic_idxs, driver_idxs, vehicle_idxs), labels"
    assert script.count(order) == 2


def test_missing_predictions_are_an_error(workspace):
    Path("data/perception_predictions.json").write_text(json.dumps({"clips": {}}))
    with pytest.raises(ValueError, match="No perception predictions"):
        inputs_of(input_source="predictions")


def test_missing_fusion_label_is_an_error(workspace):
    path = Path("AIDE_dataset/annotation/0010.json")
    label = json.loads(path.read_text())
    del label["multi_label_manual"]
    path.write_text(json.dumps(label))
    with pytest.raises(KeyError):
        inputs_of()


def test_training_scripts_never_read_the_test_split():
    for script in (ROOT / "Training").glob("*.py"):
        assert not re.search(r"testing\.csv", script.read_text()), script.name


def test_runtime_preprocessing_matches_training(workspace):
    inputs = perception.preprocess(perception.read_clip("AIDE_dataset/0010"))
    dataset = AIDEUnifiedDataset("data/testing.csv", task="driver_action", scale_by_frames=False, num_frames=4)
    assert torch.equal(inputs["driver_action"][0], dataset[0][0])
    fused = AIDEUnifiedDataset("data/testing.csv", task="all", scale_by_frames=False)[0][0]
    assert torch.equal(inputs["fusion_incar"][0], fused[0])
    assert inputs["emotion"].min() < 0 <= inputs["fusion_incar"].min()


def test_lookup_and_scores():
    a, b = (1, 0, 0, 0), (0, 0, 0, 0)
    majority, table = ev.fit_lookup([((0,), a), ((0,), a), ((1,), b)])
    assert majority == a and table == {(0,): a, (1,): b}
    result = ev.score([a, a, b, b], [a, b, b, b])
    assert result["exact_match"] == 0.75 and result["clips"] == 4
    assert result["per_label"]["Driving Assist"] == {"f1": pytest.approx(2 / 3), "support": 2}


def test_full_pipeline_runs(workspace):
    os.makedirs("Saved_Models")
    for task, name in perception.CHECKPOINTS["val"].items():
        torch.save(perception.build(task).state_dict(), f"Saved_Models/{name}")
    torch.save(AllClassifier_V2(5, 3, 7, 5, pretrained=False).state_dict(), "Saved_Models/fusion.pth")

    def run(*command):
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        result = subprocess.run([sys.executable, str(ROOT / command[0]), *command[1:]], env=env,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return result.stdout

    run("Predict_Perception.py")
    assert len(json.loads(Path("data/perception_predictions.json").read_text())["clips"]) == 13
    run("Evaluate_Fusion.py", "--model", "Saved_Models/fusion.pth", "--split", "testing")
    report = json.loads(Path("reports/fusion_testing.json").read_text())
    groups = report["results"]["predictions"]["fusion"]
    assert [groups[g]["clips"] for g in ("all", "auto_labelled", "without_suspected_label_errors")] == [4, 1, 3]
    assert "95th percentile" in run("Run_Full_Model.py", "--fusion", "Saved_Models/fusion.pth", "--warmup", "1")
