import sys
import numpy as np
import pandas as pd
from qboost import QBoost
from tqdm import tqdm

CLASSIFIER_COLS = ["cnn", "mobilenet", "resnet", "efficientnet", "svm"]
LAMBDA_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
                 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 1.8, 1.9, 2.0]


def load_split(csv_path, prob_threshold=0.5):
    df = pd.read_csv(csv_path)
    y_true_01 = df["label"].to_numpy(dtype=int)
    y_target_pm1 = np.where(y_true_01 == 1, 1.0, -1.0)

    # Convert continuous scores in [0, 1] to weak classifier outputs in {-1.0, +1.0}
    probs = df[CLASSIFIER_COLS].to_numpy(
        dtype=float)  # [num_samples, num_classifiers]
    # [num_classifiers, num_samples]
    weak_pm1 = np.where(probs >= prob_threshold, 1.0, -1.0).T

    return df, y_true_01, y_target_pm1, weak_pm1


def format_selected_classifiers(best_w):
    selected = [name for name, bit in zip(
        CLASSIFIER_COLS, best_w.tolist()) if bit == 1]
    return ", ".join(selected) if selected else "none"


def build_markdown_table(rows):
    headers = [
        "reg_lambda",
        "best_w",
        "selected_classifiers",
        "best_cost",
        "train_acc",
        "test_acc",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append(
            f"| {r['reg_lambda']} "
            f"| `{r['best_w_str']}` "
            f"| {r['selected_classifiers']} "
            f"| {r['best_cost']:.6f} "
            f"| {r['train_acc'] * 100:.2f}% "
            f"| {r['test_acc'] * 100:.2f}% |"
        )
    return "\n".join(lines)


def main():
    train_csv = "../ml/artifacts/train_fit_predictions.csv"
    test_csv = "../ml/artifacts/test_predictions.csv"
    output_csv = "qboost_lambda_results.csv"

    train_df, y_train_01, y_train_pm1, X_train_pm1 = load_split(train_csv)
    test_df, y_test_01, _, X_test_pm1 = load_split(test_csv)

    results = []
    progress = tqdm(LAMBDA_VALUES, desc="Lambda sweep", file=sys.stderr)

    for lam in progress:
        progress.set_postfix(reg_lambda=lam)

        qboost = QBoost(
            y_pred=X_train_pm1,
            y_target=y_train_pm1,
            num_classifiers=len(CLASSIFIER_COLS),
            layers=2,
            reg_lambda=lam,
        )
        best_cost, best_w = qboost.run_algo(shots=2048, opt_maxiter=80)

        train_preds = qboost.predict_labels(X_train_pm1, threshold=0.0)
        test_preds = qboost.predict_labels(X_test_pm1, threshold=0.0)

        train_acc = float(np.mean(train_preds == y_train_01))
        test_acc = float(np.mean(test_preds == y_test_01))

        results.append({
            "reg_lambda": lam,
            "best_w_str": "".join(str(int(x)) for x in best_w),
            "selected_classifiers": format_selected_classifiers(best_w),
            "best_cost": float(best_cost),
            "train_acc": train_acc,
            "test_acc": test_acc,
        })

        train_df[f"qboost_pred_lam_{lam}"] = train_preds
        test_df[f"qboost_pred_lam_{lam}"] = test_preds

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)

    train_df.to_csv("train_with_qboost_preds.csv", index=False)
    test_df.to_csv("test_with_qboost_preds.csv", index=False)

    print(build_markdown_table(results))


if __name__ == "__main__":
    main()
