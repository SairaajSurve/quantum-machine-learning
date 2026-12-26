import os
import joblib
import numpy as np
from PIL import Image, ImageFile
from skimage.feature import hog
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA_DIR = "../../data"
SAVE_PATH = "models/svm_hog_weak.joblib"
IMG_SIZE = 128
MAX_SAMPLES = 8000  # Capped for fast training and low RAM on 16 GB systems


def extract_features(image_path):
    try:
        with Image.open(image_path) as img:
            gray = np.asarray(img.convert("L").resize(
                (IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    except Exception:
        gray = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    return feat.astype(np.float32)


def load_dataset(root_dir, max_samples=MAX_SAMPLES):
    items = []
    class_map = {"cat": 0, "cats": 0, "dog": 1, "dogs": 1}
    for folder in sorted(os.listdir(root_dir)):
        folder_path = os.path.join(root_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        label = class_map.get(folder.lower())
        if label is None:
            continue
        for fname in sorted(os.listdir(folder_path)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                items.append((os.path.join(folder_path, fname), label))

    rng = np.random.default_rng(42)
    if len(items) > max_samples:
        idx = rng.choice(len(items), size=max_samples, replace=False)
        items = [items[i] for i in idx]

    X, y = [], []
    for path, label in items:
        X.append(extract_features(path))
        y.append(label)
    return np.vstack(X), np.array(y, dtype=np.int64)


def train():
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    X, y = load_dataset(DATA_DIR)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)

    # Regularized C=0.2 keeps the SVM intentionally modest/generalizing for ensembling
    base_svm = make_pipeline(
        StandardScaler(),
        LinearSVC(C=0.2, max_iter=3000, random_state=42),
    )
    model = CalibratedClassifierCV(base_svm, cv=3)
    model.fit(X_train, y_train)

    val_preds = model.predict(X_val)
    print(f"[HOG-SVM] Val Acc: {accuracy_score(y_val, val_preds):.4f}")

    joblib.dump(model, SAVE_PATH)
    print(f"Saved model to {SAVE_PATH}")


def predict_proba(image_path, model_path=SAVE_PATH):
    model = joblib.load(model_path)
    feat = extract_features(image_path).reshape(1, -1)
    return float(model.predict_proba(feat)[0, 1])


if __name__ == "__main__":
    train()
