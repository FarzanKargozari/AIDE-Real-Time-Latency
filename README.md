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

The AIDE videos and annotations are not included. Request them from the dataset authors (see [`third_party/aide-dataset/`](third_party/aide-dataset/)) and place them in `AIDE_Dataset/` at the repository root, or set `AIDE_ROOT` to their location.

## Training and evaluation

Run every command from the repository root, in this order. Each split has one job: `training.csv` trains, `validation.csv` chooses the best epoch, and `testing.csv` is used once at the end.

```bash
# 1. Train the four perception models
python Training/DriverAction_Training.py
python Training/ResNet_EmotionTraining.py
python Training/Traffic_Training.py
python Training/VehicleAction_Training.py

# 2. Save their predictions for every clip
python Predict_Perception.py

# 3. Train the fusion model; its best epoch is chosen using predicted inputs
python Training/AllModel_Training.py

# 4. Evaluate while developing, then once on the test split
python Evaluate_Fusion.py --model Saved_Models/full_input_model_v4_annotations_seed42.pth
python Evaluate_Fusion.py --model Saved_Models/full_input_model_v4_annotations_seed42.pth --split testing

# 5. Measure latency
python Run_Full_Model.py
```

Checkpoints are saved to `Saved_Models/` (not committed). An existing checkpoint with the same name is loaded and training continues from it.

### What the evaluation reports

`Evaluate_Fusion.py` scores whole clips, not single frames, with 95% bootstrap intervals. It compares two kinds of input:

- **predictions:** the outputs of the four perception models. This measures the whole system.
- **annotations:** the dataset's own labels. This measures the fusion model alone, as if perception were perfect.

It also reports two simple baselines (the most common answer, and a lookup table on the four perception values), and separate scores for manually and automatically labelled clips.

`Run_Full_Model.py` reports loading, preprocessing and inference time separately, as mean, median and 95th percentile.

### Limits

- Results from this evaluation have not been produced yet.
- The fusion labels (`multi_label_manual`) were added to the AIDE annotation files for this project. They are not in the original dataset. About half were proposed by a small model that sees the same four annotations, so read the two groups of scores separately.
- With `--train-inputs predictions`, the training inputs come from models that have already seen those clips, so they are more accurate than on new clips.

### Tests

```bash
pip install pytest
pytest
```

The tests use a small made-up dataset, so they need no AIDE data.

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
├── Predict_Perception.py # Saves perception predictions for the fusion model
├── Evaluate_Fusion.py     # Clip-level evaluation with baselines
├── tests/                 # Checks on made-up data
├── ScriptingTools/        # Labelling, noise detection and label statistics
├── data/                  # Train/validation/test splits, label statistics, quick model
├── docs/                  # Project goals and accuracy targets
├── paper/                 # Paper and poster
├── third_party/           # AIDE dataset README and licence (dataset authors)
├── Run_Full_Model.py      # Measures latency of the full pipeline
├── requirements.txt
└── LICENSE
```

## Acknowledgements

The AIDE dataset is by Yang et al., *AIDE: A Vision-Driven Multi-View, Multi-Modal, Multi-Tasking Dataset for Assistive Driving Perception*, ICCV 2023.

## Licence

The code in this repository is released under the [MIT licence](LICENSE). The AIDE dataset is not included and is covered by its own terms (see [`third_party/aide-dataset/`](third_party/aide-dataset/)).
