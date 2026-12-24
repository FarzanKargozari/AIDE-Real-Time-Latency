"""Measure the latency of the full pipeline: four perception models, then the fusion model.

Three times are reported per clip:
- load: reading the camera frames from disk
- preprocess: resizing and scaling them
- inference: the four perception models and the fusion model

Waiting for frames to arrive from a live camera is not included.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from Dataset_Loaders.paths import resolve
from Models import perception
from Models.FullClassifierModel import AllClassifier_V2

LABELS = ["Driving Assist", "Enhance Breakreadiness", "Recommend Rest", "Reduce Cognitive Load"]


@torch.no_grad()
def recommend(models, fusion, inputs, device):
    """Return the recommended responses for one clip."""
    index = {task: p.argmax().view(1).to(device) for task, p in perception.predict(models, inputs, device).items()}
    logits = fusion(inputs["fusion_incar"].to(device), inputs["fusion_front"].to(device),
                    index["emotion"], index["traffic"], index["driver_action"], index["vehicle_action"])
    return dict(zip(LABELS, (torch.sigmoid(logits)[0] > 0.5).cpu().tolist()))


def summarise(name, seconds):
    ms = np.asarray(seconds) * 1000
    print(f"{name:11} mean {ms.mean():8.2f}  median {np.median(ms):8.2f}  95th percentile {np.percentile(ms, 95):8.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fusion", default="Saved_Models/full_input_model_v4_annotations_seed42.pth")
    parser.add_argument("--checkpoints", choices=list(perception.CHECKPOINTS), default="val")
    parser.add_argument("--clips", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5, help="First clips to leave out of the times")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = perception.load_all(device, args.checkpoints)
    fusion = AllClassifier_V2(5, 3, 7, 5, pretrained=False)
    fusion.load_state_dict(torch.load(args.fusion, map_location=device))
    fusion = fusion.to(device).eval()

    times = {"load": [], "preprocess": [], "inference": []}
    failed = 0
    frame_dirs = pd.read_csv("data/testing.csv").iloc[:args.clips + args.warmup, 0]
    for n, frame_dir in enumerate(tqdm(frame_dirs)):
        start = time.perf_counter()
        try:
            clip = perception.read_clip(resolve(frame_dir))
        except FileNotFoundError as error:
            failed += 1
            print(f"Skipped {os.path.basename(frame_dir.rstrip('/'))}: {error}")
            continue
        loaded = time.perf_counter()
        inputs = perception.preprocess(clip)
        ready = time.perf_counter()
        recommend(models, fusion, inputs, device)  # ends on the CPU, so all GPU work is finished
        done = time.perf_counter()
        if n >= args.warmup:
            times["load"].append(loaded - start)
            times["preprocess"].append(ready - loaded)
            times["inference"].append(done - ready)

    if not times["inference"]:
        raise SystemExit(f"No clips were timed ({failed} failed). Check the dataset path.")
    print(f"\nDevice: {device}. Clips timed: {len(times['inference'])}. Failed: {failed}.")
    for name, values in times.items():
        summarise(name, values)
    summarise("total", np.sum(list(times.values()), axis=0))


if __name__ == "__main__":
    main()
