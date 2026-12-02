"""Download official pretrained ASL letter weights, not training data."""
from pathlib import Path
from huggingface_hub import hf_hub_download
from astra_yolo_model import MODEL_REPO, MODEL_FILENAME


def main():
    folder = Path(__file__).resolve().parent
    print("Downloading verified-model-repository checkpoint to:", folder)
    path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILENAME,
        local_dir=str(folder),
    )
    path = Path(path)
    if not path.is_file() or path.stat().st_size < 1_000_000:
        raise RuntimeError("Weights missing or incomplete")
    print("Downloaded:", path)
    print("File size: %.2f MB" % (path.stat().st_size / (1024 * 1024)))
    print("Model author: Alexander Jdanoff; publisher declares MIT model license.")
    print("Only load weights from a source you trust; .pt files use PyTorch serialization.")


if __name__ == "__main__":
    main()
