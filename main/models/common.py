import os

TRAINED_MODEL_DIR = os.getenv("TRAINED_MODEL_DIR", "./models/trained")

LABELS = ["lookup_only", "reasoning_needed"]

NUM_LABELS = len(LABELS)

LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

ID_TO_LABEL = {i: label for i, label in enumerate(LABELS)}

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
EMBED_MODEL_DIR = os.getenv("EMBED_MODEL_DIR", "./models/embedding")

GRID_C = [0.01, 0.1, 1, 10]
GRID_SOLVER = ["liblinear", "saga"]
