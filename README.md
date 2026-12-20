# AIDE Real-Time Latency: multimodal driver monitoring

Training pipelines and PyTorch models for **real-time driver monitoring** and **adaptive autonomous-vehicle behaviour**, built on the [AIDE dataset](https://arxiv.org/pdf/2307.13933.pdf) (ICCV 2023).

Four models each read one signal from inside or outside the car. A fusion model combines them and recommends how the vehicle should adapt.

| Model | Script | Classes |
|---|---|---|
| Driver action | `Training/DriverAction_Training.py` | 7 (e.g. smoking, phone call, dozing off, normal driving) |
| Driver emotion | `Training/ResNet_EmotionTraining.py` | 5 (anxiety, peace, weariness, happiness, anger) |
| Traffic context | `Training/Traffic_Training.py` | 3 (traffic jam, waiting, smooth traffic) |
| Vehicle action | `Training/VehicleAction_Training.py` | 5 (parking, turning, backward, lane change, forward) |
| Fusion (all four) | `Training/AllModel_Training.py` | Driving assist, enhance brake readiness, recommend rest, reduce cognitive load |

The accompanying paper and poster are in [`paper/`](paper/): *A Real-Time Multi-modal Framework for Human-Centric Requirements Engineering in Autonomous Vehicles*.

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

The AIDE videos and annotations are not included. Request them from the dataset authors (see [`third_party/aide-dataset/`](third_party/aide-dataset/)) and place them in `AIDE_dataset/` at the repository root.

## Training

Run every command from the repository root.

```bash
python Training/DriverAction_Training.py
python Training/ResNet_EmotionTraining.py
python Training/Traffic_Training.py
python Training/VehicleAction_Training.py
python Training/AllModel_Training.py      # fusion model
```

- Checkpoints are saved to `Saved_Models/` (not committed).
- Training stops early when validation accuracy stops improving.
- Learning-rate warm-up and adaptive scheduling are built in.
- Train/validation loss and validation accuracy are logged every epoch.

To run the full pipeline with trained checkpoints:

```bash
python Run_Full_Model.py
```

## Data quality tools

`ScriptingTools/` contains the scripts used to clean the labels before training:

- `noise_detection.py` finds suspected mislabelled samples with cleanlab and writes them to `data/combined_suspected_folders.json`, which the fusion model skips.
- `train_quick_model.py` and `auto_label.py` train a small model and use it to propose labels.
- `label_distribution.py` and `multi_label_distribution.py` compute class weights for imbalanced labels.

## Project structure

```
├── Dataset_Loaders/       # PyTorch datasets (AIDEUnified_Dataset.py)
├── Models/                # Emotion, semi and full classifier models
├── Training/              # One training script per model, plus the fusion model
├── ScriptingTools/        # Labelling, noise detection and label statistics
├── data/                  # Train/validation/test splits, label statistics, quick model
├── docs/                  # Project goals and accuracy targets
├── paper/                 # Paper and poster
├── third_party/           # AIDE dataset README and licence (dataset authors)
├── Run_Full_Model.py      # Runs all trained models together
├── requirements.txt
└── LICENSE
```

## Acknowledgements

The AIDE dataset is by Yang et al., *AIDE: A Vision-Driven Multi-View, Multi-Modal, Multi-Tasking Dataset for Assistive Driving Perception*, ICCV 2023.

## Licence

The code in this repository is released under the [MIT licence](LICENSE). The AIDE dataset is not included and is covered by its own terms (see [`third_party/aide-dataset/`](third_party/aide-dataset/)).
