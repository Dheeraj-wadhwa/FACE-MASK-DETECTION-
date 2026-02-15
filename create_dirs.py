import os

dirs = [
    "dataset",
    "dataset/with_mask",
    "dataset/without_mask",
    "face_detector",
]

for d in dirs:
    try:
        if not os.path.exists(d):
            os.makedirs(d)
            print(f"Created {d}")
        else:
            print(f"{d} already exists")
    except Exception as e:
        print(f"Error creating {d}: {e}")
