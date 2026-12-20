"""
STEP 3: Grad-CAM for your trained ConvNeXt-Base brain tumor model.

What this script does
  1. Loads best_val.pth from your Drive (no retraining).
  2. Predicts every test image once and saves test_predictions.csv
     (also a sanity check: accuracy should be about 95.75%).
  3. Makes Grad-CAM heatmap figures:
       - correct predictions for each class
       - glioma mistakes (glioma -> notumor, glioma -> meningioma)
  4. Saves everything to Drive under  <run folder>/gradcam/

Needs: dataset at /content/data/Testing  (re-unzip it if your session was reset)
"""
import os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# ───────────────────────── CONFIG ─────────────────────────
RUN_NAME    = "convnext_cleansplit_seed42"
DRIVE_ROOT  = "/drive"                      # use "/content/drive" if that is where you mounted
TEST_DIR    = "/content/data/Testing"
N_PER_FIG   = 5                             # images per figure row
SEED        = 42
# ──────────────────────────────────────────────────────────

if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
    from google.colab import drive
    drive.mount(DRIVE_ROOT)

RUN_DIR  = f"{DRIVE_ROOT}/MyDrive/brain_tumor_checkpoints/{RUN_NAME}"
CKPT     = f"{RUN_DIR}/best_val.pth"
OUT_DIR  = f"{RUN_DIR}/gradcam"
os.makedirs(OUT_DIR, exist_ok=True)

assert os.path.exists(CKPT),     f"Checkpoint not found: {CKPT}"
assert os.path.exists(TEST_DIR), f"Test folder not found: {TEST_DIR} (unzip the dataset again)"

device      = "cuda" if torch.cuda.is_available() else "cpu"
IMG_MEAN    = [0.485, 0.456, 0.406]
IMG_STD     = [0.229, 0.224, 0.225]
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
rng         = np.random.RandomState(SEED)

# ───────────────────── MODEL (same as training) ─────────────────────
class ConvNeXtBrain(nn.Module):
    def __init__(self, num_classes=4, dropout=0.4):
        super().__init__()
        self.backbone = models.convnext_base(weights=None)   # weights come from our checkpoint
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
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()
print(f"✓ Loaded model from {CKPT}")

# ───────────────────── DATA ─────────────────────
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMG_MEAN, IMG_STD),
])
test_ds = datasets.ImageFolder(TEST_DIR, transform=eval_tf)
assert test_ds.classes == CLASS_NAMES, f"Class order mismatch: {test_ds.classes}"
print(f"✓ Test images: {len(test_ds)}")

# ───────────── STEP A: predict the whole test set once ─────────────
loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)
all_probs, all_labels = [], []
with torch.no_grad():
    for imgs, labels in loader:
        all_probs.append(torch.softmax(model(imgs.to(device)), 1).cpu().numpy())
        all_labels.append(labels.numpy())
probs  = np.concatenate(all_probs)
labels = np.concatenate(all_labels)
preds  = probs.argmax(1)

acc = (preds == labels).mean()
print(f"✓ Test accuracy (single pass): {acc*100:.2f}%   (expected about 95.75%)")
for i, c in enumerate(CLASS_NAMES):
    print(f"   recall {c:<11}: {(preds[labels == i] == i).mean()*100:.2f}%")

df = pd.DataFrame({
    "path": [s[0] for s in test_ds.samples],
    "true": [CLASS_NAMES[i] for i in labels],
    "pred": [CLASS_NAMES[i] for i in preds],
    "confidence": probs.max(1),
    **{f"p_{c}": probs[:, i] for i, c in enumerate(CLASS_NAMES)},
})
df["correct"] = df["true"] == df["pred"]
df.to_csv(f"{OUT_DIR}/test_predictions.csv", index=False)
print(f"✓ Saved test_predictions.csv")

# ───────────────────── GRAD-CAM ─────────────────────
class GradCAM:
    """Grad-CAM on the last ConvNeXt stage (7x7 feature map)."""
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        if out.requires_grad:                      # only when we run with gradients
            self.acts = out.detach()
            out.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        logits = self.model(x)
        p = torch.softmax(logits, 1)[0].detach().cpu().numpy()
        if class_idx is None:
            class_idx = int(logits.argmax(1).item())
        logits[0, class_idx].backward()
        w   = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
        return cam, p, class_idx

cam_engine = GradCAM(model, model.backbone.features[-1])

def denorm(t):
    img = t.cpu().numpy().transpose(1, 2, 0) * np.array(IMG_STD) + np.array(IMG_MEAN)
    return np.clip(img, 0, 1)

def overlay(img, cam, alpha=0.45):
    heat = plt.cm.jet(cam)[..., :3]
    return np.clip((1 - alpha) * img + alpha * heat, 0, 1)

def explain(idx):
    x, _ = test_ds[idx]
    cam, p, cls = cam_engine(x.unsqueeze(0).to(device))
    return denorm(x), overlay(denorm(x), cam), p, cls

def make_figure(indices, title, filename):
    if len(indices) == 0:
        print(f"  (no images for: {title})")
        return
    n = len(indices)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.8), squeeze=False)
    for j, idx in enumerate(indices):
        img, ov, p, cls = explain(idx)
        true_name = CLASS_NAMES[labels[idx]]
        axes[0, j].imshow(img);  axes[0, j].axis("off")
        axes[0, j].set_title(f"true: {true_name}", fontsize=10)
        axes[1, j].imshow(ov);   axes[1, j].axis("off")
        color = "green" if cls == labels[idx] else "red"
        axes[1, j].set_title(f"pred: {CLASS_NAMES[cls]} ({p[cls]*100:.0f}%)",
                             fontsize=10, color=color)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{filename}", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✓ saved {filename}")

# ───────────── STEP B: figures ─────────────
print("\nMaking Grad-CAM figures...")

# 1) Correct predictions per class
for c_idx, c_name in enumerate(CLASS_NAMES):
    ok = np.where((labels == c_idx) & (preds == c_idx))[0]
    chosen = rng.choice(ok, size=min(N_PER_FIG, len(ok)), replace=False)
    make_figure(chosen, f"Correct predictions: {c_name}", f"correct_{c_name}.png")

# 2) Glioma mistakes (the important ones)
g = CLASS_NAMES.index("glioma")
for wrong_name in ["notumor", "meningioma"]:
    w = CLASS_NAMES.index(wrong_name)
    bad = np.where((labels == g) & (preds == w))[0]
    print(f"\nglioma predicted as {wrong_name}: {len(bad)} images")
    chosen = bad[np.argsort(-probs[bad, w])][:N_PER_FIG]   # most confident mistakes first
    make_figure(chosen, f"MISTAKES: true glioma, predicted {wrong_name}",
                f"errors_glioma_as_{wrong_name}.png")

print(f"\n✓ All outputs saved in: {OUT_DIR}")
