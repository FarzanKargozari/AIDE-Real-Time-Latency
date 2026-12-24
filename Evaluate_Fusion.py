"""Evaluate the fusion model on whole clips, with predicted or annotated perception inputs.

"predictions" measures the whole system. "annotations" measures the fusion model alone, because it
assumes that the four perception models never make a mistake.

Two baselines show how much the fusion model adds:
- majority: always answers with the most common label set in the training split
- lookup: the most common label set in training for the same four perception values
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from Dataset_Loaders.AIDEUnified_Dataset import AIDEUnifiedDataset
from Models.FullClassifierModel import AllClassifier_V2

LABELS = ["Driving Assist", "Enhance Breakreadiness", "Recommend Rest", "Reduce Cognitive Load"]


def bootstrap_interval(correct, samples=2000, seed=0):
    """95% interval for the mean, resampling whole clips."""
    correct = np.asarray(correct, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(correct), (samples, len(correct)))
    return [float(x) for x in np.percentile(correct[draws].mean(axis=1), [2.5, 97.5])]


def score(targets, predictions):
    targets, predictions = np.asarray(targets, dtype=int), np.asarray(predictions, dtype=int)
    if len(targets) == 0:
        return {"clips": 0}
    exact = (targets == predictions).all(axis=1)
    per_label = {}
    for i, name in enumerate(LABELS):
        t, p = targets[:, i], predictions[:, i]
        tp, fp, fn = int((t & p).sum()), int(((1 - t) & p).sum()), int((t & (1 - p)).sum())
        per_label[name] = {"f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None, "support": int(t.sum())}
    return {
        "clips": len(targets),
        "exact_match": float(exact.mean()),
        "exact_match_95": bootstrap_interval(exact),
        "per_label": per_label,
    }


def fit_lookup(records):
    """Return (majority label set, table from perception values to the most common label set)."""
    table = defaultdict(Counter)
    for key, target in records:
        table[key][target] += 1
    majority = Counter(target for _, target in records).most_common(1)[0][0]
    return majority, {key: counts.most_common(1)[0][0] for key, counts in table.items()}


@torch.no_grad()
def run_model(model, dataset, device):
    outputs = []
    for (incar, front, emotion, traffic, driver, vehicle), _ in DataLoader(dataset, batch_size=16):
        logits = model(*(x.to(device) for x in (incar, front, emotion, traffic, driver, vehicle)))
        outputs.extend((torch.sigmoid(logits) > 0.5).int().cpu().tolist())
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Fusion checkpoint")
    parser.add_argument("--split", choices=["validation", "testing"], default="validation",
                        help="Use testing once, after every choice is final")
    parser.add_argument("--predictions", default="data/perception_predictions.json")
    parser.add_argument("--inputs", nargs="+", choices=["annotations", "predictions"],
                        default=["annotations", "predictions"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AllClassifier_V2(5, 3, 7, 5, pretrained=False)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model = model.to(device).eval()

    majority, table = fit_lookup(
        AIDEUnifiedDataset("data/training.csv", task="all", scale_by_frames=False).fusion_records())
    with open("data/auto_labeled.json") as f:
        auto_labelled = set(json.load(f))
    with open("data/combined_suspected_folders.json") as f:
        suspected = set(json.load(f))

    report = {"model": args.model, "split": args.split, "unit": "clip", "results": {}}
    for source in args.inputs:
        dataset = AIDEUnifiedDataset(f"data/{args.split}.csv", task="all", scale_by_frames=False,
                                     input_source=source, predictions_path=args.predictions)
        records, ids = dataset.fusion_records(), dataset.clip_ids()
        targets = [target for _, target in records]
        systems = {
            "fusion": run_model(model, dataset, device),
            "majority": [majority] * len(records),
            "lookup": [table.get(key, majority) for key, _ in records],
        }
        groups = {
            "all": [True] * len(ids),
            "manually_labelled": [i not in auto_labelled for i in ids],
            "auto_labelled": [i in auto_labelled for i in ids],
            "without_suspected_label_errors": [i not in suspected for i in ids],
        }
        report["results"][source] = {
            system: {group: score([t for t, k in zip(targets, keep) if k], [p for p, k in zip(preds, keep) if k])
                     for group, keep in groups.items()}
            for system, preds in systems.items()
        }

    for source, systems in report["results"].items():
        for system, groups in systems.items():
            result = groups["all"]
            low, high = result["exact_match_95"]
            print(f"{source:12} {system:9} exact match {result['exact_match']:.3f} "
                  f"(95% {low:.3f} to {high:.3f}, {result['clips']} clips)")

    out = args.out or f"reports/fusion_{args.split}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved the full report to {out}")


if __name__ == "__main__":
    main()
