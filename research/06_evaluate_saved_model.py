"""
STEP 6b: Finish the evaluation of the clean-data run WITHOUT retraining.

Your training run stopped (Colab GPU limit) before the final test. This script loads
  - best_val.pth        (best checkpoint by validation accuracy, saved during training)
  - clean_manifest.json (the exact clean train / val / test file lists)
and does the final evaluation: predictions CSVs, report, confusion matrix, results.json.

Works on GPU (fast) or CPU (slower, roughly 10-20 min without TTA).
Needs the dataset unzipped in DATA_ROOT/Training and DATA_ROOT/Testing.
"""
import os, json, numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ───────────────────────── CONFIG ─────────────────────────
RUN_NAME   = "convnext_clean_seed42"
DRIVE_ROOT = "/drive"                  # use "/content/drive" if that is where you mounted
DATA_ROOT  = "/content/data"           # folder that contains Training/ and Testing/
USE_TTA    = False                     # TTA gave no gain before; keep False (it is 8x slower, esp. on CPU)
BATCH_SIZE = 32
# ──────────────────────────────────────────────────────────

if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
    from google.colab import drive
    drive.mount(DRIVE_ROOT)

RUN_DIR   = f"{DRIVE_ROOT}/MyDrive/brain_tumor_checkpoints/{RUN_NAME}"
CKPT      = f"{RUN_DIR}/best_val.pth"
MANIFEST  = f"{RUN_DIR}/clean_manifest.json"
for p in [CKPT, MANIFEST]:
    assert os.path.exists(p), f"Missing: {p}"
print(f"✓ checkpoint: {os.path.getsize(CKPT)/1e6:.0f} MB")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✓ Device: {device}")

IMG_MEAN    = [0.485, 0.456, 0.406]
IMG_STD     = [0.229, 0.224, 0.225]
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# ───────── load the clean lists and re-point the paths to this session ─────────
man = json.load(open(MANIFEST))

def fix_path(p):
    for marker in ("/Training/", "/Testing/"):
        if marker in p:
            split_name = marker.strip("/")
            return os.path.join(DATA_ROOT, split_name, p.split(marker, 1)[1])
    return p

val_items  = [(fix_path(p), y) for p, y in man["val"]]
test_items = [(fix_path(p), y) for p, y in man["test"]]
for p, _ in (val_items[:1] + test_items[:1]):
    assert os.path.exists(p), f"Image not found: {p}\nUnzip the dataset into {DATA_ROOT}/Training and {DATA_ROOT}/Testing first."
print(f"✓ val: {len(val_items)} | test: {len(test_items)}")

# ───────────────────── model + data ─────────────────────
class ConvNeXtBrain(nn.Module):
    def __init__(self, num_classes=4, dropout=0.4):
        super().__init__()
        self.backbone = models.convnext_base(weights=None)
        in_f = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout), nn.Linear(in_f, 512), nn.GELU(),
            nn.Dropout(p=dropout / 2), nn.Linear(512, num_classes))
    def forward(self, x):
        return self.backbone(x)

model = ConvNeXtBrain().to(device)
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(IMG_MEAN, IMG_STD)])

class ImgDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y

@torch.no_grad()
def predict(items, tf, desc):
    loader = DataLoader(ImgDS(items, tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    P, L = [], []
    for imgs, ys in tqdm(loader, desc=desc):
        P.append(torch.softmax(model(imgs.to(device)), 1).cpu().numpy())
        L.append(ys.numpy())
    return np.concatenate(P), np.concatenate(L)

def save_preds(items, probs, labs, fname):
    d = pd.DataFrame({
        "path": [p for p, _ in items],
        "true": [CLASS_NAMES[i] for i in labs],
        "pred": [CLASS_NAMES[i] for i in probs.argmax(1)],
        "confidence": probs.max(1),
        **{f"p_{c}": probs[:, i] for i, c in enumerate(CLASS_NAMES)},
    })
    d["correct"] = d["true"] == d["pred"]
    d.to_csv(f"{RUN_DIR}/{fname}", index=False)

# ───────────────────── evaluation ─────────────────────
pv, lv = predict(val_items, eval_tf, "val ")
save_preds(val_items, pv, lv, "val_predictions.csv")
val_acc = (pv.argmax(1) == lv).mean()
print(f"\nValidation accuracy of the saved checkpoint: {val_acc*100:.2f}%")

print("\n" + "=" * 60 + "\nFINAL EVALUATION ON THE CLEAN TEST SET (run once)\n" + "=" * 60)
pt, lt = predict(test_items, eval_tf, "test")
save_preds(test_items, pt, lt, "test_predictions.csv")
acc = (pt.argmax(1) == lt).mean()
print(f"Clean test accuracy (no TTA): {acc*100:.2f}%  (n={len(lt)})\n")
print(classification_report(lt, pt.argmax(1), target_names=CLASS_NAMES, digits=4))

acc_tta = None
if USE_TTA:
    norm = [transforms.ToTensor(), transforms.Normalize(IMG_MEAN, IMG_STD)]
    R = transforms.Resize((224, 224))
    tfs = [
        transforms.Compose([R] + norm),
        transforms.Compose([R, transforms.RandomHorizontalFlip(p=1.0)] + norm),
        transforms.Compose([R, transforms.RandomVerticalFlip(p=1.0)] + norm),
        transforms.Compose([R, transforms.RandomRotation((90, 90))] + norm),
        transforms.Compose([R, transforms.RandomRotation((180, 180))] + norm),
        transforms.Compose([transforms.Resize((240, 240)), transforms.CenterCrop(224)] + norm),
        transforms.Compose([R, transforms.RandomRotation((-90, -90))] + norm),
        transforms.Compose([R, transforms.ColorJitter(brightness=0.15, contrast=0.15)] + norm),
    ]
    tot = None
    for i, tf in enumerate(tfs):
        pr, _ = predict(test_items, tf, f"TTA {i+1}/{len(tfs)}")
        tot = pr if tot is None else tot + pr
    acc_tta = ((tot / len(tfs)).argmax(1) == lt).mean()
    print(f"Clean test accuracy (TTA x8): {acc_tta*100:.2f}%")

cm = confusion_matrix(lt, pt.argmax(1))
plt.figure(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f"ConvNeXt-Base, clean data\nTest accuracy: {acc*100:.2f}% (n={len(lt)})",
          fontsize=13, fontweight="bold")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
plt.savefig(f"{RUN_DIR}/confusion_matrix.png", dpi=150); plt.show()

json.dump({
    "run": RUN_NAME,
    "note": "Training was interrupted by the Colab GPU limit during the last phase (D_low_lr, epoch 24/30). "
            "Evaluated the best checkpoint by validation accuracy saved up to that point.",
    "cleaning": man.get("stats"),
    "sizes": {"train": len(man["train"]), "val": len(val_items), "test": len(test_items)},
    "val_acc_of_checkpoint": float(val_acc),
    "test_acc_no_tta": float(acc), "test_acc_tta": None if acc_tta is None else float(acc_tta),
    "report_no_tta": classification_report(lt, pt.argmax(1), target_names=CLASS_NAMES, output_dict=True),
    "confusion_matrix_no_tta": cm.tolist(),
}, open(f"{RUN_DIR}/results.json", "w"), indent=2)
print(f"\n✓ Everything saved in: {RUN_DIR}")
