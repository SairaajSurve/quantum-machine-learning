import argparse
import csv
import json
import os
import joblib
import numpy as np
from PIL import Image, ImageFile
from skimage.feature import hog
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

import cnn
import efficientnet
import mobilenet
import resnet

ImageFile.LOAD_TRUNCATED_IMAGES = True

MANIFEST_PATH = "artifacts/split_manifest.json"
TRAIN_PREDS_CSV = "artifacts/train_fit_predictions.csv"
TEST_PREDS_CSV = "artifacts/test_predictions.csv"

MODEL_NAMES = ["cnn", "mobilenet", "resnet", "efficientnet", "svm"]
SVM_SAVE_PATH = "models/svm_hog_weak.joblib"


class ManifestDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        with Image.open(item["path"]) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(item["label"], dtype=torch.float32), item["path"]


def make_transforms(img_size, is_train):
    steps = [transforms.Resize((img_size, img_size))]
    if is_train:
        steps.append(transforms.RandomHorizontalFlip())
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return transforms.Compose(steps)


def predict_torch_loader(model, loader, device, desc="Predict"):
    model.eval()
    probs = {}
    with torch.no_grad():
        for x, _, paths in tqdm(loader, desc=desc, unit="batch", ascii=True):
            x = x.to(device)
            logits = model(x)
            if logits.ndim > 1:
                logits = logits.squeeze(1)
            scores = torch.sigmoid(logits).cpu().numpy().tolist()
            for p, s in zip(paths, scores):
                probs[p] = float(s)
    return probs


def run_torch_model(
    name,
    build_fn,
    params_fn,
    save_path,
    img_size,
    batch_size,
    epochs,
    lr,
    train_items,
    test_items,
    device,
    force_retrain=False,
):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    eval_train_ds = ManifestDataset(
        train_items, transform=make_transforms(img_size, is_train=False))
    test_ds = ManifestDataset(
        test_items, transform=make_transforms(img_size, is_train=False))
    eval_train_loader = DataLoader(
        eval_train_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = build_fn().to(device)

    if os.path.exists(save_path) and not force_retrain:
        ckpt = torch.load(save_path, map_location=device)
        state_dict = ckpt["model_state_dict"] if isinstance(
            ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        print(f"[{name}] Loaded checkpoint from {save_path} (skipping training)")
    else:
        train_ds = ManifestDataset(
            train_items, transform=make_transforms(img_size, is_train=True))
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            params_fn(model), lr=lr, weight_decay=1e-2 if name == "cnn" else 1e-4)

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            batch_bar = tqdm(
                train_loader, desc=f"[{name}] Epoch {epoch}/{epochs}", unit="batch", ascii=True)
            for x, y, _ in batch_bar:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                if logits.ndim > 1:
                    logits = logits.squeeze(1)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * x.size(0)
                batch_bar.set_postfix(loss=f"{loss.item():.4f}")

            print(
                f"[{name}] Epoch {epoch}/{epochs} complete | Avg Loss: {running_loss / len(train_ds):.4f}")

        torch.save({"model_state_dict": model.state_dict(),
                   "img_size": img_size}, save_path)
        print(f"[{name}] Saved checkpoint to {save_path}")

    train_probs = predict_torch_loader(
        model, eval_train_loader, device, desc=f"[{name}] Train probs")
    test_probs = predict_torch_loader(
        model, test_loader, device, desc=f"[{name}] Test probs")
    return train_probs, test_probs


def hog_feature(path, img_size=128):
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L").resize(
            (img_size, img_size)), dtype=np.float32) / 255.0
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    ).astype(np.float32)


def run_svm_model(train_items, test_items, save_path=SVM_SAVE_PATH, max_train=8000, force_retrain=False):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    if os.path.exists(save_path) and not force_retrain:
        model = joblib.load(save_path)
        print(f"[svm] Loaded checkpoint from {save_path} (skipping training)")
    else:
        rng = np.random.default_rng(42)
        if len(train_items) > max_train:
            idx = rng.choice(len(train_items), size=max_train, replace=False)
            fit_items = [train_items[i] for i in idx]
        else:
            fit_items = train_items

        X_fit = np.vstack([
            hog_feature(it["path"])
            for it in tqdm(fit_items, desc="[svm] HOG train features", unit="img", ascii=True)
        ])
        y_fit = np.array([it["label"] for it in fit_items], dtype=np.int64)

        print("[svm] Fitting CalibratedClassifierCV(LinearSVC)...")
        base_svm = make_pipeline(
            StandardScaler(),
            LinearSVC(C=0.2, max_iter=3000, random_state=42),
        )
        model = CalibratedClassifierCV(base_svm, cv=3)
        model.fit(X_fit, y_fit)
        joblib.dump(model, save_path)
        print(f"[svm] Saved checkpoint to {save_path}")

    train_probs = {
        it["path"]: float(model.predict_proba(
            hog_feature(it["path"]).reshape(1, -1))[0, 1])
        for it in tqdm(train_items, desc="[svm] Train probs", unit="img", ascii=True)
    }
    test_probs = {
        it["path"]: float(model.predict_proba(
            hog_feature(it["path"]).reshape(1, -1))[0, 1])
        for it in tqdm(test_items, desc="[svm] Test probs", unit="img", ascii=True)
    }
    return train_probs, test_probs


def write_predictions_csv(out_csv, items, preds_by_model):
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fieldnames = ["path", "label"] + MODEL_NAMES
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for it in tqdm(items, desc=f"Writing {os.path.basename(out_csv)}", unit="row", ascii=True):
            p = it["path"]
            row = {"path": p, "label": it["label"]}
            for m in MODEL_NAMES:
                row[m] = round(preds_by_model[m][p], 6)
            writer.writerow(row)
    print(f"Wrote predictions to {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true",
                        help="Ignore existing checkpoints and retrain all models")
    args = parser.parse_args()

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    train_items = manifest["train"]
    test_items = manifest["test"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_preds = {}
    test_preds = {}

    train_preds["cnn"], test_preds["cnn"] = run_torch_model(
        "cnn", cnn.WeakCNN, lambda m: m.parameters(),
        cnn.SAVE_PATH, cnn.IMG_SIZE, cnn.BATCH_SIZE, cnn.EPOCHS, cnn.LR,
        train_items, test_items, device, force_retrain=args.retrain,
    )
    train_preds["mobilenet"], test_preds["mobilenet"] = run_torch_model(
        "mobilenet", mobilenet.build_model, lambda m: m.classifier.parameters(),
        mobilenet.SAVE_PATH, mobilenet.IMG_SIZE, mobilenet.BATCH_SIZE, mobilenet.EPOCHS, mobilenet.LR,
        train_items, test_items, device, force_retrain=args.retrain,
    )
    train_preds["resnet"], test_preds["resnet"] = run_torch_model(
        "resnet", resnet.build_model, lambda m: m.fc.parameters(),
        resnet.SAVE_PATH, resnet.IMG_SIZE, resnet.BATCH_SIZE, resnet.EPOCHS, resnet.LR,
        train_items, test_items, device, force_retrain=args.retrain,
    )
    train_preds["efficientnet"], test_preds["efficientnet"] = run_torch_model(
        "efficientnet", efficientnet.build_model, lambda m: m.classifier.parameters(),
        efficientnet.SAVE_PATH, efficientnet.IMG_SIZE, efficientnet.BATCH_SIZE, efficientnet.EPOCHS, efficientnet.LR,
        train_items, test_items, device, force_retrain=args.retrain,
    )
    train_preds["svm"], test_preds["svm"] = run_svm_model(
        train_items, test_items, force_retrain=args.retrain,
    )

    write_predictions_csv(TRAIN_PREDS_CSV, train_items, train_preds)
    write_predictions_csv(TEST_PREDS_CSV, test_items, test_preds)


if __name__ == "__main__":
    main()
