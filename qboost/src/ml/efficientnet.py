import os
from PIL import Image, ImageFile
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA_DIR = "../../data"
SAVE_PATH = "models/efficientnet_b0_weak.pt"
IMG_SIZE = 192
BATCH_SIZE = 24
EPOCHS = 4
LR = 5e-4


class CatDogDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform
        class_map = {"cat": 0, "cats": 0, "dog": 1, "dogs": 1}
        for folder in sorted(os.listdir(root_dir)):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            label = class_map.get(folder.lower())
            if label is None:
                continue
            for fname in os.listdir(folder_path):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    self.samples.append(
                        (os.path.join(folder_path, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


def build_model():
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 1),
    )
    return model


def train():
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    full_ds = CatDogDataset(DATA_DIR, transform=tf)
    val_size = max(1, int(0.15 * len(full_ds)))
    train_ds, val_ds = random_split(
        full_ds, [len(full_ds) - val_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=2, pin_memory=True)

    model = build_model().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x).squeeze(1), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = (torch.sigmoid(model(x).squeeze(1)) >= 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)

        print(
            f"[EfficientNet-B0] Epoch {epoch}/{EPOCHS} | Loss: {total_loss/len(train_ds):.4f} | Val Acc: {correct/total:.4f}")

    torch.save({"model_state_dict": model.state_dict(),
               "img_size": IMG_SIZE}, SAVE_PATH)
    print(f"Saved weights to {SAVE_PATH}")


def predict_proba(image_path, weights_path=SAVE_PATH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device)
    img_size = ckpt.get("img_size", IMG_SIZE)

    model = build_model().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with Image.open(image_path) as img:
        x = tf(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        return float(torch.sigmoid(model(x).squeeze(1)).item())


if __name__ == "__main__":
    train()
