import os
import joblib
import numpy as np
from datasets import DatasetDict
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from ..data import (
    load_many_csv_datasets,
    DEFAULT_TRAIN_PATH,
    DEFAULT_CV_PATH,
    DEFAULT_TEST_PATH,
)

from ..models import (
    TRAINED_MODEL_DIR,
    EMBED_MODEL_NAME, EMBED_MODEL_DIR,
    LABEL_TO_ID,
    GRID_C, GRID_SOLVER
)

def do_TRAIN(
    train_path=None,
    cv_path=None,
    test_path=None,
    embed_model_name=None,
    embed_model_dir=None,
    output_dir=None,
):
    """
    Train logistic regression classifier on embeddings.
    Similar structure to do_FINETUNE(), but using sklearn pipeline.
    """

    output_dir = output_dir or TRAINED_MODEL_DIR
    embed_model_name = embed_model_name or EMBED_MODEL_NAME
    embed_model_dir = embed_model_dir or EMBED_MODEL_DIR

    # -----------------------------
    # Resolve paths
    # -----------------------------
    train_path = train_path or DEFAULT_TRAIN_PATH
    cv_path = cv_path or DEFAULT_CV_PATH
    test_path = test_path or DEFAULT_TEST_PATH

    os.makedirs(output_dir, exist_ok=True)

    # -----------------------------
    # Load Dataset
    # -----------------------------
    dataset: DatasetDict = load_many_csv_datasets({
        "train": train_path,
        "cv": cv_path,
        "test": test_path,
    })

    # -----------------------------
    # Encode Labels
    # -----------------------------
    def encode_label(batch):
        batch["label_id"] = LABEL_TO_ID[batch["label"]]
        return batch

    dataset = dataset.map(encode_label)

    # -----------------------------
    # Embedding Model
    # -----------------------------
    embedder = SentenceTransformer(embed_model_name, cache_folder=EMBED_MODEL_DIR)

    def embed(texts):
        return embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=32,
        )

    # -----------------------------
    # Convert text → embeddings
    # -----------------------------
    X_train = embed(dataset["train"]["text"])
    X_cv    = embed(dataset["cv"]["text"])
    X_test  = embed(dataset["test"]["text"])

    y_train = np.array(dataset["train"]["label_id"])
    y_cv    = np.array(dataset["cv"]["label_id"])
    y_test  = np.array(dataset["test"]["label_id"])

    # -----------------------------
    # Build Pipeline
    # -----------------------------
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
        )),
    ])

    # -----------------------------
    # Hyperparameter Search
    # -----------------------------
    param_grid = {
        "clf__C": GRID_C,
        "clf__solver": GRID_SOLVER,
    }

    grid = GridSearchCV(
        pipe,
        param_grid,
        scoring="f1",      # optimize F1 for positive class
        cv=5,
        verbose=1,
        n_jobs=-1,
    )

    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    print("Best parameters:", grid.best_params_)

    # -----------------------------
    # Evaluate with default threshold
    # -----------------------------
    cv_probs = best_model.predict_proba(X_cv)[:, 1]

    # -----------------------------
    # Tune threshold based on CV set
    # -----------------------------
    prec, rec, thresholds = precision_recall_curve(y_cv, cv_probs)

    f1_scores = 2 * prec * rec / (prec + rec + 1e-9)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]

    print(f"Best threshold by F1: {best_threshold:.4f}")
    print(f"Precision: {prec[best_idx]:.4f}, Recall: {rec[best_idx]:.4f}")

    # -----------------------------
    # Final Test Evaluation
    # -----------------------------
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_probs >= best_threshold).astype(int)

    print("\n=== Test Results ===")
    print(classification_report(y_test, test_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, test_pred))
    print("ROC-AUC:", roc_auc_score(y_test, test_probs))

    # -----------------------------
    # Save model, embedder, threshold
    # -----------------------------
    model_path = os.path.join(output_dir, "logreg_model.pkl")
    threshold_path = os.path.join(output_dir, "threshold.txt")
    embedder_path = os.path.join(output_dir, "embedder")

    joblib.dump(best_model, model_path)
    with open(threshold_path, "w") as f:
        f.write(str(float(best_threshold)))

    embedder.save(embedder_path)

    print(f"\nModel saved to {model_path}")
    print(f"Threshold saved to {threshold_path}")
    print(f"Embedding model saved to {embedder_path}")

    return {
        "model": best_model,
        "threshold": best_threshold,
        "embedder": embedder,
    }
