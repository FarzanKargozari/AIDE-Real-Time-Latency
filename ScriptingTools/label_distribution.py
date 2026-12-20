import json
from collections import Counter
from Dataset_Loaders.AIDEUnified_Dataset import AIDEUnifiedDataset
from torch.utils.data import DataLoader

ds = AIDEUnifiedDataset('data/training.csv', task='all')
loader = DataLoader(ds, batch_size=1, shuffle=False)

emotion_counter = Counter()
driver_action_counter = Counter()
vehicle_action_counter = Counter()
traffic_counter = Counter()

for incar, front, emotion, driver_action, vehicle_action, traffic in loader:
    emotion_counter[emotion.item()] += 1
    driver_action_counter[driver_action.item()] += 1
    vehicle_action_counter[vehicle_action.item()] += 1
    traffic_counter[traffic.item()] += 1

distribution = {
    "emotion": dict(emotion_counter),
    "driver_action": dict(driver_action_counter),
    "vehicle_action": dict(vehicle_action_counter),
    "traffic": dict(traffic_counter)
}

print(json.dumps(distribution, indent=4))

with open("data/label_distribution.json", "w") as f:
    json.dump(distribution, f, indent=4)