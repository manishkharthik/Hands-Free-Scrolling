"""
Train a static pose classifier from landmark JSON stills.

Uses data/landmarks/<label>/*.json with type == "still" (or a single-frame landmarks list).
Labels expected: scroll, shaka, idle
(right-hand index or index+middle / right-hand thumb+pinky / everything else).

Cross-validation keeps stills captured close together in the same fold (they are
near-duplicates), then picks the SVM margin that runtime.py needs before acting.

Run:
  .\\.venv\\Scripts\\python train_pose.py
"""

from __future__ import annotations

import json
import argparse

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from pose import POSE_LABELS, REQUIRED_HAND, ROOT, labels_from_scores, landmarks_to_features

LANDMARK_DIR = ROOT / "data" / "landmarks"
MODEL_PATH = ROOT / "models" / "pose_classifier.joblib"

# Stills captured within the same window count as one group for CV.
GROUP_SECONDS = 30
# Margin tuning may give up at most this much scroll/shaka recall to cut false triggers.
MAX_RECALL_LOSS = 0.05

MODEL_FACTORIES = {
    "linear-svm": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LinearSVC(max_iter=5000, dual="auto", random_state=42)),
    ]),
    "rbf-svm": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(kernel="rbf", C=3.0, gamma="scale", decision_function_shape="ovr")),
    ]),
    "random-forest": lambda: RandomForestClassifier(
        n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    "extra-trees": lambda: ExtraTreesClassifier(
        n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    "knn": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5, weights="distance")),
    ]),
    "gradient-boosting": lambda: GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=2, min_samples_leaf=2, random_state=42
    ),
    "mlp": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.001,
                                      max_iter=2000, early_stopping=True,
                                      random_state=42, tol=1e-4)),
    ]),
}

MODEL_COLORS = {"linear-svm": "#2563eb", "rbf-svm": "#7c3aed",
                "random-forest": "#059669", "extra-trees": "#d97706",
                "knn": "#0891b2", "gradient-boosting": "#db2777", "mlp": "#4f46e5"}


def choose_model_ui() -> str:
    """Small colored picker; imports Tk only when the UI is requested."""
    import tkinter as tk

    root = tk.Tk()
    root.title("Hands-Free Scrolling | Choose Model")
    root.configure(bg="#111827")
    root.resizable(False, False)
    tk.Label(root, text="Choose a pose model", font=("Segoe UI", 18, "bold"),
             fg="white", bg="#111827", padx=24, pady=18).pack()
    tk.Label(root, text="All options use the same landmark dataset and grouped CV.",
             font=("Segoe UI", 10), fg="#cbd5e1", bg="#111827").pack(pady=(0, 12))
    choice = {"name": None}

    def select(name):
        choice["name"] = name
        root.destroy()

    for name in MODEL_FACTORIES:
        tk.Button(root, text=name.replace("-", " ").title(), command=lambda n=name: select(n),
                  font=("Segoe UI", 11, "bold"), fg="white", bg=MODEL_COLORS[name],
                  activebackground=MODEL_COLORS[name], activeforeground="white",
                  relief="flat", padx=14, pady=8, width=24, cursor="hand2").pack(padx=24, pady=5)
    tk.Button(root, text="Compare all models", command=lambda: select("all"),
              font=("Segoe UI", 10), fg="#111827", bg="#e2e8f0", relief="flat",
              padx=14, pady=7, width=24, cursor="hand2").pack(padx=24, pady=(10, 20))
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return choice["name"] or "linear-svm"


def load_still_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, labels, and a capture-time group per still."""
    X: list[np.ndarray] = []
    y: list[str] = []
    groups: list[str] = []

    for label in POSE_LABELS:
        folder = LANDMARK_DIR / label
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            # Skip video sequences for this pose model.
            if data.get("type") == "video" or "frames" in data:
                continue
            landmarks = data.get("landmarks")
            if not landmarks:
                continue
            hand = data.get("handedness")
            if label in REQUIRED_HAND and hand != REQUIRED_HAND[label]:
                print(f"skip {path.name}: {label} must be {REQUIRED_HAND[label]} hand, got {hand}")
                continue
            # Old repo stills lack timestamps; checkout mtimes collapse to one group.
            # Use stable adjacent batches as a conservative CV proxy, clearly labeled below.
            if "captured_at" in data:
                group = f"{label}:time:{int(data['captured_at'] // GROUP_SECONDS)}"
            else:
                sample = str(data.get("sample", path.stem))
                try:
                    sample_num = int(sample.rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    sample_num = len(y)
                group = f"{label}:legacy-batch:{sample_num // 10}"
            X.append(landmarks_to_features(landmarks))
            y.append(data.get("label", label))
            groups.append(group)

    if not X:
        raise FileNotFoundError(
            f"No still landmark JSONs found under {LANDMARK_DIR}. "
            "Capture scroll / shaka / idle stills first."
        )
    return np.stack(X), np.array(y), np.array(groups)


def pick_margin(scores: np.ndarray, y: np.ndarray, classes: np.ndarray) -> float:
    """Raise the margin until idle stops triggering actions or action recall drops too far."""
    action = y != "idle"
    recall = lambda pred: np.mean(pred[action] == y[action])
    floor = recall(labels_from_scores(scores, classes, 0.0)) - MAX_RECALL_LOSS
    best = 0.0
    for m in np.arange(0.0, 3.01, 0.05):
        pred = labels_from_scores(scores, classes, m)
        if recall(pred) < floor:
            break
        best = float(m)
        if np.all(pred[~action] == "idle"):
            break
    return round(best, 2)


def report(title: str, y: np.ndarray, pred: np.ndarray, classes: np.ndarray) -> None:
    print(f"\n{title} accuracy: {float(np.mean(pred == y)):.3f}")
    print(classification_report(y, pred, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(classes)
    print(confusion_matrix(y, pred, labels=classes))
    false_triggers = int(np.sum((y == "idle") & (pred != "idle")))
    print(f"idle stills that would trigger an action: {false_triggers}/{int(np.sum(y == 'idle'))}")


def score_samples(clf, X: np.ndarray) -> np.ndarray:
    """Use comparable class scores for SVMs and tree probability models."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    return clf.decision_function(X)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare hand-pose classifiers.")
    parser.add_argument("--model", choices=[*MODEL_FACTORIES, "all"], default=None,
                        help="model to train, or all to compare and save every model (default: picker UI)")
    parser.add_argument("--no-ui", action="store_true", help="use --model directly without opening the picker")
    args = parser.parse_args()
    X, y, groups = load_still_dataset()
    classes = np.unique(y)
    print("Dataset (stills / capture groups):")
    for c in classes:
        print(f"  {c}: {int(np.sum(y == c))} / {len(set(groups[y == c]))}")
    if any(":legacy-batch:" in group for group in groups):
        print("  Note: legacy files lack capture timestamps; CV groups are stable batches of 10 neighboring filenames, not verified capture sessions.")

    if len(classes) < 2:
        raise RuntimeError("Need at least 2 classes to train.")

    folds = min(5, min(len(set(groups[y == c])) for c in classes))
    selected = args.model
    if not args.no_ui and selected is None:
        try:
            selected = choose_model_ui()
        except Exception as exc:
            print(f"Model picker unavailable ({exc}); comparing all models in the terminal.")
            selected = "all"
    if selected is None:
        selected = "all"
    model_names = list(MODEL_FACTORIES) if selected == "all" else [selected]
    trained = {}
    cv = StratifiedGroupKFold(folds, shuffle=True, random_state=42) if folds >= 2 else None
    for name in model_names:
        print(f"\n{'=' * 14} {name} {'=' * 14}")
        clf = MODEL_FACTORIES[name]()
        min_margin = 0.0
        if cv:
            scores = cross_val_predict(clf, X, y, cv=cv, groups=groups, method="predict_proba" if hasattr(clf, "predict_proba") else "decision_function")
            base_pred = labels_from_scores(scores, classes, 0.0)
            report(f"{folds}-fold grouped CV (margin 0)", y, base_pred, classes)
            min_margin = pick_margin(scores, y, classes)
            if min_margin > 0:
                report(f"Grouped CV (margin {min_margin})", y, labels_from_scores(scores, classes, min_margin), classes)
        else:
            print("Skipping CV: some class has < 2 capture groups. Capture more sessions.")
        clf.fit(X, y)
        trained[name] = {"model": clf, "labels": list(classes), "min_margin": min_margin,
                         "model_name": name, "feature_count": int(X.shape[1])}

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Keep a named artifact for --model switching and the legacy default artifact for compatibility.
    for name, blob in trained.items():
        path = ROOT / "models" / f"pose_classifier_{name}.joblib"
        joblib.dump(blob, path)
        print(f"Saved {path}")
    if "linear-svm" in trained:
        joblib.dump(trained["linear-svm"], MODEL_PATH)
        print(f"Default runtime model remains linear-svm at {MODEL_PATH}")
    else:
        print(f"Default runtime model unchanged at {MODEL_PATH}")

    if "idle" not in classes:
        print(
            "\nNote: no idle stills yet. Add some (wrong poses / near-misses) "
            "so the model learns when NOT to scroll or switch."
        )


if __name__ == "__main__":
    main()
