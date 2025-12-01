def do_DOWNLOAD_MODELS_TRAINED():
    from ..models import TRAINED_MODEL_DIR
    import os
    import time

    TEMP_KAGGLE_OUTPUT_PATH = os.path.join(
        os.path.dirname(
            TRAINED_MODEL_DIR.strip("/")
        ),
        f"temp_kaggle_download_{int(time.time())}",
    )

    import subprocess

    # https://www.kaggle.com/code/laamegg/reasoning-router-training
    # kaggle kernels output laamegg/reasoning-router-training -p /path/to/dest
    try:
        subprocess.run(
            [
                "kaggle",
                "kernels",
                "output",
                "laamegg/reasoning-router-training",
                "-p",
                TEMP_KAGGLE_OUTPUT_PATH,
            ],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Kaggle command failed with exit code {e.returncode}"
        )
    
    import shutil
    if os.path.exists(TRAINED_MODEL_DIR):
        print(f"Removing existing trained model directory: {TRAINED_MODEL_DIR}")
        shutil.rmtree(TRAINED_MODEL_DIR)
    print(f"Moving the downloaded models to {TRAINED_MODEL_DIR}")
    shutil.move(
        os.path.join(
            TEMP_KAGGLE_OUTPUT_PATH, "trained",
        ),
        TRAINED_MODEL_DIR,
    )
    print(f"Cleaning up temporary directory: {TEMP_KAGGLE_OUTPUT_PATH}")
    shutil.rmtree(TEMP_KAGGLE_OUTPUT_PATH)
    print(f"Quick check the downloaded files...")
    for file_name in ["logreg_model.pkl", "threshold.txt", "embedder"]:
        assert file_name in os.listdir(TRAINED_MODEL_DIR), f"File {file_name} not found in {TRAINED_MODEL_DIR}"
    
    print(f"TRAINED models downloaded successfully to {TRAINED_MODEL_DIR}")
