import json
import os
import random
import time
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA_DIR = "../../data"
OUT_PATH = "artifacts/split_manifest.json"
TEST_RATIO = 0.20
SEED = 42
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CLASS_MAP = {"cat": 0, "cats": 0, "dog": 1, "dogs": 1}


def is_readable_image(path):
    try:
        with Image.open(path) as img:
            img.load()  # Decodes image data once instead of opening and decoding twice
            _ = img.convert("RGB")
        return True
    except Exception:
        return False


def main():
    start = time.time()
    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)

    candidate_files = []
    for folder in sorted(os.listdir(DATA_DIR)):
        folder_path = os.path.join(DATA_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        label = CLASS_MAP.get(folder.lower())
        if label is None:
            continue

        for fname in sorted(os.listdir(folder_path)):
            if fname.lower().endswith(VALID_EXTS):
                candidate_files.append(
                    (os.path.abspath(os.path.join(folder_path, fname)), label))

    print(
        f"Found {len(candidate_files)} candidate image files in {DATA_DIR}. Checking readability...")

    records = []
    skipped = 0
    for idx, (fpath, label) in enumerate(candidate_files, start=1):
        if is_readable_image(fpath):
            records.append({"path": fpath, "label": label})
        else:
            skipped += 1

        if idx % 1000 == 0 or idx == len(candidate_files):
            elapsed = time.time() - start
            print(
                f"Processed {idx}/{len(candidate_files)} files ({skipped} skipped) in {elapsed:.1f}s")

    rng = random.Random(SEED)
    rng.shuffle(records)

    test_count = max(1, int(len(records) * TEST_RATIO))
    test_items = records[:test_count]
    train_items = records[test_count:]

    manifest = {
        "seed": SEED,
        "test_ratio": TEST_RATIO,
        "train": train_items,
        "test": test_items,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Done in {time.time() - start:.1f}s | Valid: {len(records)} | Train: {len(train_items)} | Test: {len(test_items)}")
    print(f"Saved split manifest to {OUT_PATH}")


if __name__ == "__main__":
    main()
