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

Install dependencies:
```bash
pip install -r requirements.txt

