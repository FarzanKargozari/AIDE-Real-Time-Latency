from Dataset_Loaders.AIDEUnified_Dataset import AIDEUnifiedDataset
from Dataset_Loaders.AIDEUnified_Dataset import EMOTION_LABELS, DRIVER_ACTION_LABEL, TRAFFIC_LABELS, VECHICLE_ACTION_LABELS
from torch.utils.data import DataLoader

ds = AIDEUnifiedDataset('data/validation.csv', task='emotion')
loader = DataLoader(ds, batch_size=1, shuffle=True)
for face, emotion in loader:
    print("\n[Emotion]")
    print("Face Shape:", face.shape)
    print("Emotion:", EMOTION_LABELS[emotion.item()])
    break

ds = AIDEUnifiedDataset('data/validation.csv', task='driver_action')
loader = DataLoader(ds, batch_size=1, shuffle=True)
for face, driver_action in loader:
    print("\n[Driver Action]")
    print("Face Shape:", face.shape)
    print("Driver Action:", DRIVER_ACTION_LABEL[driver_action.item()])
    break

ds = AIDEUnifiedDataset('data/validation.csv', task='traffic')
loader = DataLoader(ds, batch_size=1, shuffle=True)
for front, traffic in loader:
    print("\n[Traffic]")
    print("Front Shape:", front.shape)
    print("Traffic:", TRAFFIC_LABELS[traffic.item()])
    break

ds = AIDEUnifiedDataset('data/validation.csv', task='vehicle_action')
loader = DataLoader(ds, batch_size=1, shuffle=True)
for front, vehicle_action in loader:
    print("\n[Vehicle Action]")
    print("Front Shape:", front.shape)
    print("Vehicle Action:", VECHICLE_ACTION_LABELS[vehicle_action.item()])
    break

ds = AIDEUnifiedDataset('data/validation.csv', task='all')
loader = DataLoader(ds, batch_size=1, shuffle=True)

for incar, front, emotion, driver_action, vehicle_action, traffic in loader:
    print("\n[Unified Sample]")
    print("In-Car Image Shape:", incar.shape)
    print("Front View Image Shape:", front.shape)

    print("Emotion:", EMOTION_LABELS[emotion.item()])
    print("Driver Action:", DRIVER_ACTION_LABEL[driver_action.item()])
    print("Vehicle Action:", VECHICLE_ACTION_LABELS[vehicle_action.item()])
    print("Traffic:", TRAFFIC_LABELS[traffic.item()])
    break