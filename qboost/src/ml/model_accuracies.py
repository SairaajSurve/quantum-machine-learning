import csv
import numpy as np
from sklearn.metrics import accuracy_score

TRAIN_PREDS_CSV = "artifacts/train_fit_predictions.csv"
TEST_PREDS_CSV = "artifacts/test_predictions.csv"
MODEL_NAMES = ["cnn", "mobilenet", "resnet", "efficientnet", "svm"]
THRESHOLD = 0.5


def compute_accuracies(csv_path, threshold=THRESHOLD):
    y_true = []
    probs_by_model = {m: [] for m in MODEL_NAMES}

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y_true.append(int(row["label"]))
            for m in MODEL_NAMES:
                probs_by_model[m].append(float(row[m]))

    y_arr = np.array(y_true, dtype=np.int64)
    results = []
    for m in MODEL_NAMES:
        y_pred = (
            np.array(probs_by_model[m], dtype=np.float64) >= threshold).astype(int)
        acc = accuracy_score(y_arr, y_pred)
        results.append((m, len(y_arr), acc))
    return results


def print_md_table(title, rows):
    print(f"\n### {title}\n")
    print("| Model | Samples | Accuracy | Percentage |")
    print("|---|---:|---:|---:|")
    for model_name, count, acc in rows:
        print(f"| {model_name} | {count} | {acc:.4f} | {acc * 100:.2f}% |")


def main():
    train_rows = compute_accuracies(TRAIN_PREDS_CSV)
    test_rows = compute_accuracies(TEST_PREDS_CSV)

    print_md_table("Train Accuracy", train_rows)
    print_md_table("Test Accuracy", test_rows)


if __name__ == "__main__":
    main()
