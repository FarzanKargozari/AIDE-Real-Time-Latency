import pandas as pd
import os
import json

df = pd.read_csv('data/training.csv', header=None)
df.columns = ['folder', 'annotation_path']

emotion_indices = []
for annotation_path in df['annotation_path']:
    if not os.path.exists(annotation_path):
        print(f"Skipping missing file: {annotation_path}")
        continue
    with open(annotation_path, 'r') as f:
        data = json.load(f)
        emotion = data.get('emotion', None)
        emotion_indices.append(emotion)

print("Unique emotion indices:", set(emotion_indices))
print("Out-of-bounds emotion indices:", [e for e in emotion_indices if e is not None and e >= 5])
print(df['annotation_path'].head(10))
with open('AIDE_Dataset/annotation/2317.json', 'r') as f:
    data = json.load(f)
    print(data)


