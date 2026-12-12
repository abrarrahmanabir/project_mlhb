"""Pre-download model weights into HF_HOME (run on the login node, which has internet)."""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import MODELS  # noqa: E402

tags = sys.argv[1:] or list(MODELS)
for tag in tags:
    hf = MODELS[tag]["hf"]
    path = snapshot_download(hf, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py",
                                                 "tokenizer*"])
    print(tag, hf, path, flush=True)
