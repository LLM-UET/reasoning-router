import time
import sys
import os
import joblib
from sentence_transformers import SentenceTransformer

from ..models import (
    ID_TO_LABEL,
    TRAINED_MODEL_DIR,
)

class Inferer:
    def __init__(self, input_model_dir: str | None = None, silent=False):
        if silent:
            def LOG_INFO(msg: str):
                pass
        else:
            def LOG_INFO(msg: str):
                print(f"[INFO] {msg}", file=sys.stderr)
        self.LOG_INFO = LOG_INFO

        input_model_dir = input_model_dir or TRAINED_MODEL_DIR
        self.LOG_INFO(f"Loading models from: {input_model_dir}...")

        # Load embedding model
        embedder_path = os.path.join(input_model_dir, "embedder")
        self.LOG_INFO(f"Loading embedding model from: {embedder_path}")
        self.embedder = SentenceTransformer(embedder_path)

        # Load Logistic Regression model
        model_path = os.path.join(input_model_dir, "logreg_model.pkl")
        self.LOG_INFO(f"Loading classifier from: {model_path}")
        self.model = joblib.load(model_path)

        # Load threshold
        threshold_path = os.path.join(input_model_dir, "threshold.txt")
        with open(threshold_path, "r") as f:
            self.threshold = float(f.read().strip())
        self.LOG_INFO(f"Decision threshold set to: {self.threshold}")

        self.ID_TO_LABEL = ID_TO_LABEL

    def infer(self, text: str):
        self.LOG_INFO(f"Got input text: {text}")
        start_time = time.monotonic_ns()

        # Embed
        embedding = self.embedder.encode([text], convert_to_numpy=True, normalize_embeddings=True)

        # Predict probability
        prob = self.model.predict_proba(embedding)[0, 1]

        # Thresholding
        pred_id = 1 if prob >= self.threshold else 0
        label = self.ID_TO_LABEL[pred_id]

        end_time = time.monotonic_ns()
        elapsed_ms = (end_time - start_time) / 1_000_000
        self.LOG_INFO(f"Inference completed in {elapsed_ms:.2f} ms")
        self.LOG_INFO(f"Predicted probability: {prob:.4f}, label: {label}")

        return label


def do_INFER(text: str, input_model_dir=None, silent=False, interactive=False):
    inferer = Inferer(input_model_dir=input_model_dir, silent=silent)

    if not interactive:
        return inferer.infer(text=text)
    else:
        print("Entering interactive mode. Type 'exit' to quit.")
        while True:
            user_input = input("Input text: ")
            if user_input.lower() in ["exit", "quit", "q"]:
                print("Terminating.")
                break
            result = inferer.infer(text=user_input)
            print(f"Result: {result}")
        return ""
