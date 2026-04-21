import os
import json

TRACK_FILE = "file_tracker.json"

def load_tracker():
    if os.path.exists(TRACK_FILE):
        with open(TRACK_FILE, "r") as f:
            return json.load(f)
    return {}

def save_tracker(tracker):
    with open(TRACK_FILE, "w") as f:
        json.dump(tracker, f, indent=2)

def get_new_or_updated_files(folder_path):
    tracker = load_tracker()
    updated_files = []

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)

        if not os.path.isfile(file_path):
            continue

        last_modified = os.path.getmtime(file_path)

        if file not in tracker or tracker[file] < last_modified:
            updated_files.append(file_path)
            tracker[file] = last_modified

    save_tracker(tracker)
    return updated_files