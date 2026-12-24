"""Run the four perception models on every clip and save their predictions for the fusion model."""
import argparse
import json
import os

import pandas as pd
import torch
from tqdm import tqdm

from Dataset_Loaders.paths import resolve
from Models import perception


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", choices=list(perception.CHECKPOINTS), default="val")
    parser.add_argument("--splits", nargs="+", default=["training", "validation", "testing"])
    parser.add_argument("--out", default="data/perception_predictions.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = perception.load_all(device, args.checkpoints)

    clips, failed = {}, []
    for split in args.splits:
        for frame_dir, label_path in tqdm(pd.read_csv(f"data/{split}.csv").itertuples(index=False), desc=split):
            clip_id = os.path.splitext(os.path.basename(label_path))[0]
            try:
                inputs = perception.preprocess(perception.read_clip(resolve(frame_dir)))
            except FileNotFoundError as error:
                failed.append(clip_id)
                print(f"Skipped {clip_id}: {error}")
                continue
            probs = perception.predict(models, inputs, device)
            clips[clip_id] = {
                task: {"index": int(p.argmax()), "probabilities": [round(float(x), 6) for x in p]}
                for task, p in probs.items()
            }

    with open(args.out, "w") as f:
        json.dump({"checkpoints": args.checkpoints, "failed": failed, "clips": clips}, f)
    print(f"Saved predictions for {len(clips)} clips to {args.out} ({len(failed)} failed)")


if __name__ == "__main__":
    main()
