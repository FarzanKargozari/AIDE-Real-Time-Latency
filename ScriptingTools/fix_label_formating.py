import os
import json

AIDE_ANNOTATION_DIR = "AIDE_dataset/annotation"

FIELDS_MAP = {
    "emotion": "emotion_label",
    "traffic": "scene_centric_context_label",
    "driver_action": "driver_behavior_label",
    "vehicle_action": "vehicle_based_context_label",
    "multi_classification": "multi_label_manual"
}

def ask_user_choices():
    print("Which fields do you want to fix formatting for? Choose any (separate by commas):")
    print("Options: emotion, traffic, driver_action, vehicle_action, multi_classification")
    user_input = input("Your choices: ").lower().replace(" ", "")
    return [x for x in user_input.split(",") if x in FIELDS_MAP]

def fix_label_fields(annotation_dir, fields_to_fix):
    total_files = 0
    fixed_files = 0

    for root, _, files in os.walk(annotation_dir):
        for file in files:
            if not file.endswith(".json"):
                continue

            path = os.path.join(root, file)
            try:
                with open(path, 'r') as f:
                    data = json.load(f)

                original_data = data.copy()

                for key in fields_to_fix:
                    field = FIELDS_MAP[key]
                    if field not in data:
                        continue

                    if key == "multi_classification" and isinstance(data[field], list):
                        data[field] = [label.strip().title() for label in data[field]]
                    elif isinstance(data[field], str):
                        data[field] = data[field].strip().title()

                if data != original_data:
                    with open(path, 'w') as f:
                        json.dump(data, f, indent=2)
                    fixed_files += 1

                total_files += 1

            except Exception as e:
                print(f"[ERROR] Failed to process {path}: {e}")

    print(f"\nProcessed {total_files} files.")
    print(f"Formatted and updated {fixed_files} files.")

if __name__ == "__main__":
    chosen_fields = ask_user_choices()
    if not chosen_fields:
        print("No valid fields selected. Exiting.")
    else:
        fix_label_fields(AIDE_ANNOTATION_DIR, chosen_fields)
