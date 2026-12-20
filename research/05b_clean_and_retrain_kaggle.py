"""
STEP 6 (KAGGLE VERSION): Clean the dataset, then retrain ConvNeXt-Base with the SAME settings as before.

Cleaning rules (confirmed copy = dHash distance <= 3 AND pixel correlation >= 0.98):
  1. Find groups of copies across Training + Testing (union-find).
  2. Group has conflicting labels            -> drop the whole group (train and test).
  3. Group contains a TEST image             -> keep ONE test image, remove every TRAIN copy (no leakage).
  4. Group is train-only                     -> keep ONE train image.
  5. Validation = stratified 15% of the cleaned training images (one image per copy group,
     so copies can never sit on both sides of the split).
  6. The test set is only used once, at the very end.

Training settings are unchanged from Step 1 (so only the DATA changes).

Run time: about 1 hour on a GPU. Needs the Kaggle dataset "brain-tumor-mri-dataset" added as input.
"""
import os, gc, json, random, numpy as np, pandas as pd, torch, torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ───────────────────────── CONFIG ─────────────────────────
SEED         = 42
VAL_FRACTION = 0.15
BATCH_SIZE   = 32
NEAR_T       = 3        # max differing hash bits (of 64) to consider a pair
CORR_T       = 0.98     # pixel correlation needed to confirm a copy
OVERSAMPLE_W = [5.0, 1.0, 1.0, 1.0]   # unchanged from Step 1 (glioma, meningioma, notumor, pituitary)
LOSS_W       = [5.0, 1.0, 1.0, 1.0]   # unchanged. For the ablation use 1.0s and a new RUN_NAME
RUN_NAME     = "convnext_clean_seed42"
# ──────────────────────────────────────────────────────────

def find_dir(name):
    """Find the folder called Training / Testing anywhere inside /kaggle/input."""
    for root, dirs, _ in os.walk("/kaggle/input"):
        if name in dirs:
            return os.path.join(root, name)
    raise FileNotFoundError(f"No '{name}' folder under /kaggle/input. Did you add the dataset?")

TRAIN_DIR = find_dir("Training")
TEST_DIR  = find_dir("Testing")
print("Training folder:", TRAIN_DIR)
print("Testing folder :", TEST_DIR)

RUN_DIR = f"/kaggle/working/{RUN_NAME}"     # Kaggle saves this folder as the notebook output
os.makedirs(RUN_DIR, exist_ok=True)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
gc.collect(); torch.cuda.empty_cache()

random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✓ Device: {device}" + (f" | {torch.cuda.get_device_name(0)}" if device == "cuda" else ""))

IMG_MEAN    = [0.485, 0.456, 0.406]
IMG_STD     = [0.229, 0.224, 0.225]
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# ═════════════════════ PART 1: CLEAN THE DATA ═════════════════════
print("\n" + "=" * 60 + "\nPART 1: CLEANING THE DATASET\n" + "=" * 60)

train_full = datasets.ImageFolder(TRAIN_DIR)      # only lists files (no transform)
test_full  = datasets.ImageFolder(TEST_DIR)
assert train_full.classes == CLASS_NAMES and test_full.classes == CLASS_NAMES
paths  = [s[0] for s in train_full.samples] + [s[0] for s in test_full.samples]
labels = np.array([s[1] for s in train_full.samples] + [s[1] for s in test_full.samples])
n_train, n_test = len(train_full.samples), len(test_full.samples)
N = n_train + n_test
print(f"Before cleaning: train={n_train} | test={n_test}")

POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def fingerprint(path):
    im = Image.open(path).convert("L")
    a  = np.asarray(im.resize((9, 8), Image.LANCZOS), dtype=np.int16)
    h  = np.packbits((a[:, 1:] > a[:, :-1]).flatten())                  # 64-bit hash
    v  = np.asarray(im.resize((64, 64), Image.LANCZOS), dtype=np.float32).flatten()
    return h, (v - v.mean()) / (v.std() + 1e-6)

H = np.zeros((N, 8), dtype=np.uint8)
V = np.zeros((N, 4096), dtype=np.float32)
for i, p in enumerate(tqdm(paths, desc="fingerprints")):
    H[i], V[i] = fingerprint(p)

# candidate pairs by hash, then confirmed by pixel correlation
parent = list(range(N))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)

n_cand = n_conf = 0
chunk = 128
for s in tqdm(range(0, N, chunk), desc="matching"):
    e = min(N, s + chunk)
    d = POP[H[s:e, None, :] ^ H[None, :, :]].sum(-1)
    d[np.arange(N)[None, :] <= np.arange(s, e)[:, None]] = 99          # each pair once (j > i)
    ii, jj = np.nonzero(d <= NEAR_T)
    for a, b in zip(ii + s, jj):
        n_cand += 1
        if float((V[a] * V[b]).mean()) >= CORR_T:
            n_conf += 1
            union(int(a), int(b))
print(f"Candidate pairs: {n_cand} | confirmed copies: {n_conf}")

groups = {}
for i in range(N):
    groups.setdefault(find(i), []).append(i)

keep_train, keep_test = [], []
stats = {"groups": len(groups), "conflict_groups": 0, "conflict_images_dropped": 0,
         "train_removed_leak": 0, "test_removed_repeat": 0, "train_removed_repeat": 0}
for members in groups.values():
    members = sorted(members)
    tr = [m for m in members if m < n_train]
    te = [m for m in members if m >= n_train]
    if len(set(labels[members])) > 1:                 # conflicting labels -> drop everything
        stats["conflict_groups"] += 1
        stats["conflict_images_dropped"] += len(members)
        continue
    if te:                                            # leaked into test -> keep 1 test image, drop train copies
        keep_test.append(te[0])
        stats["test_removed_repeat"] += len(te) - 1
        stats["train_removed_leak"]  += len(tr)
    else:                                             # train-only group -> keep 1 image
        keep_train.append(tr[0])
        stats["train_removed_repeat"] += len(tr) - 1

def counts(idx):
    c = np.bincount(labels[np.array(idx, dtype=int)], minlength=4)
    return {n: int(k) for n, k in zip(CLASS_NAMES, c)}

print("\nRemoved:")
print(f"  train images that were copies of TEST images : {stats['train_removed_leak']}")
print(f"  train images that repeated another train one : {stats['train_removed_repeat']}")
print(f"  test images that repeated another test one   : {stats['test_removed_repeat']}")
print(f"  groups with CONFLICTING labels               : {stats['conflict_groups']} "
      f"({stats['conflict_images_dropped']} images dropped)")
print(f"\nTrain class counts  before: {counts(range(n_train))}")
print(f"Train class counts  after : {counts(keep_train)}")
print(f"Test  class counts  before: {counts(range(n_train, N))}")
print(f"Test  class counts  after : {counts(keep_test)}")

# group-aware validation split (train already has ONE image per copy group)
keep_train = np.array(keep_train)
tr_idx, va_idx = train_test_split(keep_train, test_size=VAL_FRACTION,
                                  stratify=labels[keep_train], random_state=SEED)
train_items = [(paths[i], int(labels[i])) for i in tr_idx]
val_items   = [(paths[i], int(labels[i])) for i in va_idx]
test_items  = [(paths[i], int(labels[i])) for i in keep_test]
print(f"\n✓ Final sizes -> train: {len(train_items)} | val: {len(val_items)} | test: {len(test_items)}")
print(f"  train: {counts(tr_idx)}")
print(f"  val  : {counts(va_idx)}")

json.dump({"train": train_items, "val": val_items, "test": test_items,
           "stats": stats, "near_t": NEAR_T, "corr_t": CORR_T, "seed": SEED},
          open(f"{RUN_DIR}/clean_manifest.json", "w"))
print(f"✓ Saved clean_manifest.json (reuse it for ViT and other models)")

# ═════════════════════ PART 2: TRAIN ═════════════════════
print("\n" + "=" * 60 + "\nPART 2: TRAINING (same settings as Step 1)\n" + "=" * 60)

train_tf = transforms.Compose([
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
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMG_MEAN, IMG_STD),
])

class ImgDS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y

train_ds = ImgDS(train_items, train_tf)
val_ds   = ImgDS(val_items,   eval_tf)
test_ds  = ImgDS(test_items,  eval_tf)

ow = np.array(OVERSAMPLE_W)
sampler = WeightedRandomSampler([ow[y] for _, y in train_items], len(train_items))
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,   num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,   num_workers=2, pin_memory=True)

criterion = nn.CrossEntropyLoss(weight=torch.tensor(LOSS_W).to(device), label_smoothing=0.05)

class ConvNeXtBrain(nn.Module):
    def __init__(self, num_classes=4, dropout=0.4):
        super().__init__()
        self.backbone = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        in_f = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout), nn.Linear(in_f, 512), nn.GELU(),
            nn.Dropout(p=dropout / 2), nn.Linear(512, num_classes))
    def forward(self, x):
        return self.backbone(x)

model = ConvNeXtBrain().to(device)

@torch.no_grad()
def predict(loader, desc="eval"):
    model.eval()
    P, L = [], []
    for imgs, ys in tqdm(loader, desc=f"  {desc}", leave=False):
        P.append(torch.softmax(model(imgs.to(device)), 1).cpu().numpy())
        L.append(ys.numpy())
    return np.concatenate(P), np.concatenate(L)

@torch.no_grad()
def predict_tta(items):
    model.eval()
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
    total, labs = None, None
    for i, tf in enumerate(tfs):
        print(f"  TTA {i+1}/{len(tfs)}...")
        pr, lb = predict(DataLoader(ImgDS(items, tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2))
        total = pr if total is None else total + pr
        labs = lb
    return total / len(tfs), labs

BEST_PATH = f"{RUN_DIR}/best_val.pth"
history = []

def run_phase(name, epochs, max_lr, best_val, use_onecycle=True):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*60}\n{name} | trainable params: {trainable:,}\n{'='*60}")
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=max_lr / 10, weight_decay=1e-4)
    if use_onecycle:
        scheduler = OneCycleLR(optimizer, max_lr=max_lr, steps_per_epoch=len(train_loader),
                               epochs=epochs, pct_start=0.2)
    else:
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, eta_min=1e-8)
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for imgs, ys in tqdm(train_loader, desc="  train", leave=False):
            imgs, ys = imgs.to(device), ys.to(device)
            out  = model(imgs)
            loss = criterion(out, ys)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if use_onecycle:
                scheduler.step()
            correct += (out.argmax(1) == ys).sum().item()
            total   += ys.size(0)
        if not use_onecycle:
            scheduler.step()
        pv, lv = predict(val_loader, "val")
        val_acc = (pv.argmax(1) == lv).mean()
        history.append({"phase": name, "epoch": ep, "train_acc": correct / total, "val_acc": float(val_acc)})
        print(f"[{name} {ep:02d}/{epochs}] Train {correct/total*100:.2f}% | Val {val_acc*100:.2f}%", end="")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(best_state, BEST_PATH)
            print("  ✓ NEW BEST (saved)")
        else:
            print()
        gc.collect(); torch.cuda.empty_cache()
    if best_state:
        model.load_state_dict(best_state)
    return best_val

for p in model.backbone.features.parameters():
    p.requires_grad = False
best = run_phase("A_head", epochs=10, max_lr=3e-4, best_val=0.0)

for stage in list(model.backbone.features.children())[-2:]:
    for p in stage.parameters():
        p.requires_grad = True
best = run_phase("B_top2", epochs=25, max_lr=1e-4, best_val=best)

for p in model.parameters():
    p.requires_grad = True
best = run_phase("C_full", epochs=20, max_lr=2e-5, best_val=best)
best = run_phase("D_low_lr", epochs=30, max_lr=5e-6, best_val=best, use_onecycle=False)
print(f"\n✓ Best VALIDATION accuracy: {best*100:.2f}%")

# ═════════════════ PART 3: FINAL TEST (ONCE) + SAVE PREDICTIONS ═════════════════
print("\n" + "=" * 60 + "\nFINAL EVALUATION ON THE CLEAN TEST SET (run once)\n" + "=" * 60)
model.load_state_dict(torch.load(BEST_PATH, map_location=device))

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

pv, lv = predict(val_loader, "val");  save_preds(val_items,  pv, lv, "val_predictions.csv")
pt, lt = predict(test_loader, "test"); save_preds(test_items, pt, lt, "test_predictions.csv")
acc_plain = (pt.argmax(1) == lt).mean()
print(f"Clean test accuracy (no TTA): {acc_plain*100:.2f}%")

ptta, ltta = predict_tta(test_items)
acc_tta = (ptta.argmax(1) == ltta).mean()
print(f"Clean test accuracy (TTA x8): {acc_tta*100:.2f}%\n")

print("Report (no TTA):")
print(classification_report(lt, pt.argmax(1), target_names=CLASS_NAMES, digits=4))
cm = confusion_matrix(lt, pt.argmax(1))
plt.figure(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f"ConvNeXt-Base, clean data\nTest accuracy: {acc_plain*100:.2f}% (n={len(lt)})",
          fontsize=13, fontweight="bold")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
plt.savefig(f"{RUN_DIR}/confusion_matrix.png", dpi=150); plt.show()

json.dump({
    "run": RUN_NAME, "seed": SEED, "oversample_weights": OVERSAMPLE_W, "loss_weights": LOSS_W,
    "cleaning": stats, "sizes": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
    "best_val_acc": float(best), "test_acc_no_tta": float(acc_plain), "test_acc_tta": float(acc_tta),
    "report_no_tta": classification_report(lt, pt.argmax(1), target_names=CLASS_NAMES, output_dict=True),
    "confusion_matrix_no_tta": cm.tolist(), "history": history,
}, open(f"{RUN_DIR}/results.json", "w"), indent=2)
print(f"\n✓ Everything saved in: {RUN_DIR}")
