"""
STEP 5: Verify the duplicate pairs by eye + apply a STRICTER second check.

The hash check in Step 4 is coarse (64 bits), so some flagged pairs may be look-alikes
and not true copies. Here each flagged TEST->TRAIN pair gets:
  - byte_identical : the two files are exactly the same bytes
  - pixel correlation on 64x64 grayscale (1.0 = same picture, even if resized / re-saved)
A pair is "confirmed" when correlation >= CORR_T.

Needs (all from earlier steps):
  <run folder>/analysis/test_duplicate_flags.csv
  <run folder>/gradcam/test_predictions.csv
Output: <run folder>/analysis/pair_verification.csv + figures
"""
import os, hashlib, numpy as np, pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

# ───────────────────────── CONFIG ─────────────────────────
RUN_NAME   = "convnext_cleansplit_seed42"
DRIVE_ROOT = "/drive"                 # use "/content/drive" if that is where you mounted
CORR_T     = 0.98                     # correlation needed to call a pair a confirmed copy
N_SHOW     = 6                        # pairs per figure
SEED       = 42
# ──────────────────────────────────────────────────────────

if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
    from google.colab import drive
    drive.mount(DRIVE_ROOT)

RUN_DIR  = f"{DRIVE_ROOT}/MyDrive/brain_tumor_checkpoints/{RUN_NAME}"
FLAG_CSV = f"{RUN_DIR}/analysis/test_duplicate_flags.csv"
PRED_CSV = f"{RUN_DIR}/gradcam/test_predictions.csv"
OUT_DIR  = f"{RUN_DIR}/analysis"
for p in [FLAG_CSV, PRED_CSV]:
    assert os.path.exists(p), f"Missing: {p}"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
rng = np.random.RandomState(SEED)

flags = pd.read_csv(FLAG_CSV)
pairs = flags[flags.leak_into_train].copy().reset_index(drop=True)
print(f"Flagged test->train pairs from Step 4: {len(pairs)}")
for p in pairs.test_path.head(1).tolist() + pairs.nearest_train_path.head(1).tolist():
    assert os.path.exists(p), f"Image not found: {p}  (is the dataset unzipped in /content/data?)"

# ───────────────────── stricter check ─────────────────────
def gray64(path):
    im = Image.open(path).convert("L").resize((64, 64), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32).flatten()
    return (a - a.mean()) / (a.std() + 1e-6)

def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

corrs, same_bytes = [], []
for t, r in tqdm(zip(pairs.test_path, pairs.nearest_train_path), total=len(pairs), desc="verifying"):
    corrs.append(float((gray64(t) * gray64(r)).mean()))
    same_bytes.append(md5(t) == md5(r))
pairs["pixel_corr"]     = corrs
pairs["byte_identical"] = same_bytes
pairs["confirmed"]      = pairs.pixel_corr >= CORR_T
pairs["label_conflict"] = pairs.true != pairs.train_label

print("\n" + "=" * 60 + "\nRESULT OF THE STRICTER CHECK\n" + "=" * 60)
print(f"byte-identical files          : {pairs.byte_identical.sum()}")
print(f"confirmed copies (corr >= {CORR_T}): {pairs.confirmed.sum()}")
print(f"flagged but NOT confirmed     : {(~pairs.confirmed).sum()}  (look-alikes / different images)")
print(f"confirmed copies with DIFFERENT labels: {(pairs.confirmed & pairs.label_conflict).sum()}")
print("\nCorrelation of flagged pairs (summary):")
print(pairs.pixel_corr.describe().round(3).to_string())
print("\nConfirmed copies by true class:")
print(pairs[pairs.confirmed].true.value_counts().reindex(CLASS_NAMES).fillna(0).astype(int).to_string())

pairs.to_csv(f"{OUT_DIR}/pair_verification.csv", index=False)

# ───────────── accuracy with only CONFIRMED leaks removed ─────────────
pred = pd.read_csv(PRED_CSV).merge(
    pairs[["test_path", "confirmed"]], left_on="path", right_on="test_path", how="left")
pred["confirmed"] = pred["confirmed"].fillna(False).astype(bool)

print("\n" + "=" * 60 + "\nTEST ACCURACY (single pass) WITHOUT CONFIRMED LEAKS\n" + "=" * 60)
kept = pred[~pred.confirmed]
print(f"all test images        : {pred.correct.mean()*100:6.2f}%  (n={len(pred)})")
print(f"confirmed leaks only   : {pred[pred.confirmed].correct.mean()*100:6.2f}%  (n={pred.confirmed.sum()})")
print(f"without confirmed leaks: {kept.correct.mean()*100:6.2f}%  (n={len(kept)})")
print("\nPer class, WITHOUT confirmed leaks:")
for c in CLASS_NAMES:
    s = kept[kept.true == c]
    print(f"  {c:<11}: recall {s.correct.mean()*100:6.2f}%   (n={len(s)})")

# ───────────────────── figures (look at them!) ─────────────────────
def load_rgb(p):
    return np.asarray(Image.open(p).convert("RGB").resize((224, 224)))

def show_pairs(df, title, filename):
    if len(df) == 0:
        print(f"  (nothing to show for: {title})")
        return
    df = df.head(N_SHOW)
    n = len(df)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 7.2), squeeze=False)
    for j, (_, r) in enumerate(df.iterrows()):
        axes[0, j].imshow(load_rgb(r.test_path));          axes[0, j].axis("off")
        axes[0, j].set_title(f"TEST: {r.true}", fontsize=10)
        axes[1, j].imshow(load_rgb(r.nearest_train_path)); axes[1, j].axis("off")
        bad = r.true != r.train_label
        axes[1, j].set_title(f"TRAIN: {r.train_label}\ncorr={r.pixel_corr:.3f}",
                             fontsize=10, color="red" if bad else "black")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{filename}", dpi=140, bbox_inches="tight")
    plt.show()
    print(f"  ✓ saved {filename}")

def sample(df):
    return df.sample(n=min(N_SHOW, len(df)), random_state=SEED) if len(df) else df

print("\nFigures:")
show_pairs(sample(pairs[pairs.confirmed & ~pairs.label_conflict]),
           "Confirmed copies (top = test, bottom = train)", "pairs_confirmed.png")
show_pairs(pairs[~pairs.confirmed].sort_values("pixel_corr").head(N_SHOW),
           "Flagged but NOT confirmed (lowest correlation)", "pairs_not_confirmed.png")
show_pairs(sample(pairs[pairs.confirmed & pairs.label_conflict]),
           "Confirmed copies with CONFLICTING labels", "pairs_label_conflict.png")
show_pairs(sample(pairs[pairs.confirmed & (pairs.true == "notumor")]),
           "Confirmed copies: no-tumor class", "pairs_notumor.png")

print(f"\n✓ Saved in: {OUT_DIR}")
