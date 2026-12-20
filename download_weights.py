"""Download the trained weights (about 350 MB) from the Hugging Face Hub into ./models/best_val.pth

GitHub does not accept files over 100 MB, so the weights live in a Hugging Face model repository.

"""
import os
from huggingface_hub import hf_hub_download

REPO_ID = "arsalnaveed/neurolens-convnext-weights"     
FILENAME = "best_val.pth"

dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(dest, exist_ok=True)
path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, local_dir=dest)
print("Saved to", path)
