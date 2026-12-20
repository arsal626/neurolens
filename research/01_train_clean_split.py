"""
STEP 1: ConvNeXt-Base brain tumor classifier with a PROPER split.

What changed vs colab_final.py
  1. Training folder is split 85% train / 15% validation (stratified, fixed seed).
  2. Best checkpoint is chosen on the VALIDATION set only.
  3. The Testing folder is used ONE time at the very end.
  4. The split is saved to Drive so ViT / other models can reuse the exact same split.
  5. Class-imbalance settings are in one CONFIG block, so you can run ablations later.
  6. Final numbers are saved to results.json (use these numbers in your report).
"""
import os, gc, json, random, numpy as np, torch, torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from google.colab import drive

# ───────────────────────── CONFIG ─────────────────────────
SEED            = 42
VAL_FRACTION    = 0.15
BATCH_SIZE      = 32
OVERSAMPLE_W    = [5.0, 1.0, 1.0, 1.0]   # sampler weights  (glioma, meningioma, notumor, pituitary)
LOSS_W          = [5.0, 1.0, 1.0, 1.0]   # loss weights. Set both to 1.0 for the "no correction" ablation
RUN_NAME        = "convnext_cleansplit_seed42"
# ──────────────────────────────────────────────────────────

drive.mount('/drive', force_remount=True)
DRIVE_DIR = f"/drive/MyDrive/brain_tumor_checkpoints/{RUN_NAME}"
os.makedirs(DRIVE_DIR, exist_ok=True)
os.makedirs("/content/checkpoints", exist_ok=True)
os.makedirs("/content/results", exist_ok=True)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
gc.collect(); torch.cuda.empty_cache()

random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✓ Device: {device}")
if device == "cuda":
    print(f"✓ GPU   : {torch.cuda.get_device_name(0)}")

IMG_MEAN    = [0.485, 0.456, 0.406]
IMG_STD     = [0.229, 0.224, 0.225]
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
train_dir   = "/content/data/Training"
test_dir    = "/content/data/Testing"

# ───────────────────── TRANSFORMS ─────────────────────
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=30),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
    transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.8, 1.2)),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMG_MEAN, IMG_STD),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
])
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMG_MEAN, IMG_STD),
])

# ───────────────── TRAIN / VAL SPLIT ──────────────────
# Two views of the same folder: one with augmentation, one without.
full_aug  = datasets.ImageFolder(train_dir, transform=train_transform)
full_eval = datasets.ImageFolder(train_dir, transform=eval_transform)
assert full_aug.classes == CLASS_NAMES, f"Class order mismatch: {full_aug.classes}"

targets = np.array(full_aug.targets)
train_idx, val_idx = train_test_split(
    np.arange(len(targets)), test_size=VAL_FRACTION,
    stratify=targets, random_state=SEED)

# Save the split so every other model can reuse it
with open(f"{DRIVE_DIR}/split_indices.json", "w") as f:
    json.dump({"seed": SEED, "val_fraction": VAL_FRACTION,
               "train_idx": train_idx.tolist(), "val_idx": val_idx.tolist()}, f)

train_ds = Subset(full_aug,  train_idx)    # augmented
val_ds   = Subset(full_eval, val_idx)      # clean
test_ds  = datasets.ImageFolder(test_dir, transform=eval_transform)   # touched once, at the end

# Oversampling is computed on the TRAIN part only
ow = np.array(OVERSAMPLE_W)
sample_weights = ow[targets[train_idx]]
sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                          num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"\n✓ Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
for name, idx in [("train", train_idx), ("val", val_idx)]:
    counts = np.bincount(targets[idx], minlength=4)
    print(f"  {name}: " + ", ".join(f"{c}={n}" for c, n in zip(CLASS_NAMES, counts)))

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(LOSS_W).to(device), label_smoothing=0.05)

# ───────────────────── MODEL ──────────────────────────
class ConvNeXtBrain(nn.Module):
    def __init__(self, num_classes=4, dropout=0.4):
        super().__init__()
        self.backbone = models.convnext_base(
            weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        in_f = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_f, 512),
            nn.GELU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)

model = ConvNeXtBrain().to(device)
print(f"✓ ConvNeXt-Base | Params: {sum(p.numel() for p in model.parameters()):,}")

# ─────────────────── EVALUATION ───────────────────────
@torch.no_grad()
def evaluate(loader, desc="eval"):
    model.eval()
    preds, labs = [], []
    for imgs, labels in tqdm(loader, desc=f"  {desc}", leave=False):
        out = model(imgs.to(device))
        preds.extend(out.argmax(1).cpu().numpy())
        labs.extend(labels.numpy())
    preds, labs = np.array(preds), np.array(labs)
    return (preds == labs).mean(), preds, labs


@torch.no_grad()
def evaluate_tta(root_dir):
    """8-pass TTA on a folder. Only call this on the TEST set, once."""
    model.eval()
    norm = [transforms.ToTensor(), transforms.Normalize(IMG_MEAN, IMG_STD)]
    R = transforms.Resize((224, 224))
    tta_tf = [
        transforms.Compose([R] + norm),
        transforms.Compose([R, transforms.RandomHorizontalFlip(p=1.0)] + norm),
        transforms.Compose([R, transforms.RandomVerticalFlip(p=1.0)] + norm),
        transforms.Compose([R, transforms.RandomRotation((90, 90))] + norm),
        transforms.Compose([R, transforms.RandomRotation((180, 180))] + norm),
        transforms.Compose([transforms.Resize((240, 240)), transforms.CenterCrop(224)] + norm),
        transforms.Compose([R, transforms.RandomRotation((-90, -90))] + norm),
        transforms.Compose([R, transforms.ColorJitter(brightness=0.15, contrast=0.15)] + norm),
    ]
    all_probs, all_labels = None, None
    for i, tf in enumerate(tta_tf):
        print(f"  TTA {i+1}/{len(tta_tf)}...")
        loader = DataLoader(datasets.ImageFolder(root_dir, transform=tf),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        probs, labs = [], []
        for imgs, labels in loader:
            probs.extend(torch.softmax(model(imgs.to(device)), 1).cpu().numpy())
            labs.extend(labels.numpy())
        probs = np.array(probs)
        if all_probs is None:
            all_probs, all_labels = probs, np.array(labs)
        else:
            all_probs += probs
    all_probs /= len(tta_tf)
    preds = all_probs.argmax(1)
    return (preds == all_labels).mean(), preds, all_labels


BEST_PATH = f"{DRIVE_DIR}/best_val.pth"

def save_best(state, acc):
    torch.save(state, BEST_PATH)
    torch.save(state, f"/content/checkpoints/{RUN_NAME}_best_val.pth")
    print(f"  ✓ Saved best (val {acc*100:.2f}%)")

# ─────────────────── PHASE RUNNER ─────────────────────
history = []

def run_phase(name, epochs, max_lr, best_val, use_onecycle=True):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*60}\n{name} | trainable params: {trainable:,}\n{'='*60}")

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=max_lr / 10, weight_decay=1e-4)
    if use_onecycle:
        scheduler = OneCycleLR(optimizer, max_lr=max_lr,
                               steps_per_epoch=len(train_loader),
                               epochs=epochs, pct_start=0.2)
    else:
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, eta_min=1e-8)

    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for imgs, labels in tqdm(train_loader, desc="  train", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            out  = model(imgs)
            loss = criterion(out, labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if use_onecycle:
                scheduler.step()
            correct += (out.argmax(1) == labels).sum().item()
            total   += labels.size(0)
        if not use_onecycle:
            scheduler.step()

        val_acc, _, _ = evaluate(val_loader, "val")     # <-- VALIDATION, not test
        tr_acc = correct / total
        history.append({"phase": name, "epoch": ep, "train_acc": tr_acc, "val_acc": val_acc})
        print(f"[{name} {ep:02d}/{epochs}] Train {tr_acc*100:.2f}% | Val {val_acc*100:.2f}%", end="")

        if val_acc > best_val:
            best_val   = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            save_best(best_state, val_acc)
            print("  ✓ NEW BEST")
        else:
            print()
        gc.collect(); torch.cuda.empty_cache()

    if best_state:
        model.load_state_dict(best_state)
    return best_val

# ─────────────────────── TRAINING ─────────────────────
# Phase A: head only
for p in model.backbone.features.parameters():
    p.requires_grad = False
best = run_phase("A_head", epochs=10, max_lr=3e-4, best_val=0.0)

# Phase B: unfreeze top 2 stages
for stage in list(model.backbone.features.children())[-2:]:
    for p in stage.parameters():
        p.requires_grad = True
best = run_phase("B_top2", epochs=25, max_lr=1e-4, best_val=best)

# Phase C: full fine-tune
for p in model.parameters():
    p.requires_grad = True
best = run_phase("C_full", epochs=20, max_lr=2e-5, best_val=best)

# Phase D: low-LR fine-tune
best = run_phase("D_low_lr", epochs=30, max_lr=5e-6, best_val=best, use_onecycle=False)

print(f"\n✓ Best VALIDATION accuracy: {best*100:.2f}%")

# ─────────────── FINAL: TEST SET, ONCE ────────────────
print("\n" + "="*60 + "\nFINAL TEST EVALUATION (run once)\n" + "="*60)
model.load_state_dict(torch.load(BEST_PATH, map_location=device))

test_acc, test_preds, test_labels = evaluate(test_loader, "test")
print(f"Test accuracy (no TTA): {test_acc*100:.2f}%")

tta_acc, tta_preds, tta_labels = evaluate_tta(test_dir)
print(f"Test accuracy (TTA x8): {tta_acc*100:.2f}%\n")
print(classification_report(tta_labels, tta_preds, target_names=CLASS_NAMES, digits=4))

cm = confusion_matrix(tta_labels, tta_preds)
plt.figure(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f"ConvNeXt-Base (clean split)\nTest Accuracy (TTA): {tta_acc*100:.2f}%",
          fontsize=13, fontweight="bold")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
plt.savefig(f"{DRIVE_DIR}/confusion_matrix.png", dpi=150)
plt.show()

results = {
    "run": RUN_NAME, "seed": SEED,
    "oversample_weights": OVERSAMPLE_W, "loss_weights": LOSS_W,
    "best_val_acc": float(best),
    "test_acc_no_tta": float(test_acc),
    "test_acc_tta": float(tta_acc),
    "report": classification_report(tta_labels, tta_preds, target_names=CLASS_NAMES,
                                    output_dict=True),
    "confusion_matrix": cm.tolist(),
    "history": history,
}
with open(f"{DRIVE_DIR}/results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\n✓ Everything saved in: {DRIVE_DIR}")
