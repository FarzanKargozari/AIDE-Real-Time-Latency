# 🚗 AIDE Real-Time Latency: Multimodal Driver Monitoring & Adaptation

This repository contains training pipelines and deep learning models for **real-time driver monitoring** and **adaptive autonomous vehicle behavior** using the **AIDE dataset**.  
It supports independent training for driver action, driver emotion, vehicle action, and traffic context, as well as a **fusion model** for multi-label adaptive driving recommendations.

---

## ✨ Features
- **Driver Action Recognition** → `DriverAction_Training.py` (7 driver activities).  
- **Driver Emotion Recognition** → `ResNet_EmotionTraining.py` (5 emotional states).  
- **Traffic Scene Classification** → `Traffic_Training.py` (3 traffic contexts).  
- **Vehicle Action Recognition** → `VehicleAction_Training.py` (5 maneuvers).  
- **Fusion Model** → `AllModel_Training.py` integrates all four tasks and outputs **adaptive driving strategies**:
  - Driving Assist  
  - Enhance Brake Readiness  
  - Recommend Rest  
  - Reduce Cognitive Load  

---

## 📦 Requirements
- Python 3.10+  
- PyTorch 2.4+  
- Torchvision  
- tqdm  
- scikit-learn  
- pandas  

Install dependencies with:
```bash
pip install -r requirements.txt
## 📂 Dataset
- This project uses the **AIDE Unified Dataset**.  
- Training and testing splits are defined in:
  - `training.csv`
  - `testing.csv`  

- Data loading is handled by:
Dataset_Loaders/AIDEUnified_Dataset.py

Each entry in the CSV points to:
- **Folder path** (video or image sequence)  
- **Annotation JSON** (with driver emotion, traffic context, driver action, and vehicle action labels)  

---

## 🏋️ Training Instructions

Run the training scripts for each task independently, or train the full integrated model.

### Driver Action Recognition
```bash
python Training/DriverAction_Training.py
python Training/ResNet_EmotionTraining.py
Driver Emotion Recognition
python Training/ResNet_EmotionTraining.py
Traffic Scene Classification
python Training/Traffic_Training.py
Vehicle Action Recognition
python Training/VehicleAction_Training.py
Fusion Model (All Tasks Combined)
python Training/AllModel_Training.py
Notes

All trained model checkpoints are saved automatically in:
Saved_Models/
Training will stop early if validation accuracy does not improve (patience threshold).

Learning rate warmup and adaptive scheduling are built in.

Logs are printed per-epoch, including train/val loss and validation accuracy.

├── Dataset_Loaders/
│   └── AIDEUnified_Dataset.py       # Dataset loader
├── Training/
│   ├── DriverAction_Training.py     # Driver action recognition
│   ├── ResNet_EmotionTraining.py    # Driver emotion recognition
│   ├── Traffic_Training.py          # Traffic context classification
│   ├── VehicleAction_Training.py    # Vehicle action recognition
│   └── AllModel_Training.py         # Fusion model
├── Saved_Models/                    # Stores checkpoints (.pth)
├── training.csv                     # Training split
├── testing.csv                      # Validation split
├── label_distribution.json          # Label stats
├── multi_label_distribution_manual.json # Label stats for fusion model
└── README.md                        # Project documentation
Acknowledgments

AIDE Dataset for providing multimodal driver and environment data.

PyTorch & Torchvision for model architectures.

Research supported by ongoing work in human-centered autonomous vehicle adaptation.


