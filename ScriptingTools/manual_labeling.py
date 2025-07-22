import cv2
import os
import json
import time

BASE_PATH = 'AIDE_dataset'
ANNOTATIONS_PATH = os.path.join(BASE_PATH, 'annotation')
LABEL_KEYS = {
    ord('d'): 'Driving Assist',
    ord('b'): 'Enhance Breakreadiness',
    ord('r'): 'Recommend Rest',
    ord('c'): 'Reduce Cognitive Load'
}
CONFIRM_KEY = 13 
SKIP_KEY = ord('s')
CLEAR_KEY = ord('x')
QUIT_KEY = 27

def label_video_pair(folder_name):
    current_labels = set()
    confirmed = False
    skip = False

    incar_path = os.path.join(BASE_PATH, folder_name, 'incar.mp4')
    front_path = os.path.join(BASE_PATH, folder_name, 'front.mp4')
    annotation_path = os.path.join(ANNOTATIONS_PATH, f"{folder_name}.json")

    incar_cap = cv2.VideoCapture(incar_path)
    front_cap = cv2.VideoCapture(front_path)

    print(f"\nLabeling folder: {folder_name}")
    print("Keys:")
    print("  D/B/R/C to label")
    print("  ENTER to confirm")
    print("  X to clear")
    print("  S to skip")
    print("  ESC to quit\n")

    while incar_cap.isOpened() and front_cap.isOpened() and not confirmed and not skip:
        ret1, frame1 = incar_cap.read()
        ret2, frame2 = front_cap.read()

        if not ret1 or not ret2:
            incar_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            front_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame1 = cv2.resize(frame1, (400, 300))
        frame2 = cv2.resize(frame2, (400, 300))
        combined = cv2.hconcat([frame1, frame2])
        cv2.imshow("Labeling", combined)

        key = cv2.waitKey(30) & 0xFF
        if key in LABEL_KEYS:
            label = LABEL_KEYS[key]
            current_labels.add(label)
            print(f"✔ Added: {label}")
        elif key == CONFIRM_KEY:
            confirmed = True
        elif key == CLEAR_KEY:
            current_labels.clear()
            print("Cleared labels.")
        elif key == SKIP_KEY:
            skip = True
            print("Skipping...")
        elif key == QUIT_KEY:
            print("Exit requested.")
            exit(0)

    incar_cap.release()
    front_cap.release()
    cv2.destroyAllWindows()
    time.sleep(0.2)

    if confirmed:
        with open(annotation_path, 'r') as f:
            data = json.load(f)
        data['multi_label_manual'] = list(current_labels)
        with open(annotation_path, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Saved labels: {list(current_labels)}")
    elif skip:
        print("Skipped without saving.")

def label_all_folders():
    folders = sorted(f for f in os.listdir(BASE_PATH)
                     if os.path.isdir(os.path.join(BASE_PATH, f)) and f.isdigit())

    for folder in folders:
        annotation_file = os.path.join(ANNOTATIONS_PATH, f"{folder}.json")
        if not os.path.exists(annotation_file):
            print(f"No annotation found for {folder}, skipping...")
            continue

        with open(annotation_file, 'r') as f:
            existing = json.load(f)
            if 'multi_label_manual' in existing:
                print(f"✔ Already labeled {folder}, skipping.")
                continue

        label_video_pair(folder)

if __name__ == "__main__":
    print("Manual Video Labeler for AIDE Dataset")
    print("- Press D/B/R/C to label")
    print("- Press ENTER to confirm")
    print("- Press X to clear, S to skip, ESC to quit\n")
    label_all_folders()
