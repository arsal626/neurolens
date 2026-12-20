"""
STEP 4: (a) duplicate / leakage check, (b) calibration, (c) "abstain when unsure" analysis.

Runs on CPU in a few minutes. No model needed: it uses test_predictions.csv
saved by the Grad-CAM script.

Needs:
  /content/data/Training and /content/data/Testing  (dataset unzipped)
  <run folder>/gradcam/test_predictions.csv          (from Step 3)
  <run folder>/split_indices.json                    (from Step 1)

Output folder: <run folder>/analysis/
"""
import os, json, numpy as np, pandas as pd
from PIL import Image
from torchvision import datasets
import matplotlib.pyplot as plt
from tqdm import tqdm

# ───────────────────────── CONFIG ─────────────────────────
RUN_NAME   = "convnext_cleansplit_seed42"
DRIVE_ROOT = "/drive"                     # use "/content/drive" if that is where you mounted
TRAIN_DIR  = "/content/data/Training"
TEST_DIR   = "/content/data/Testing"
NEAR_T     = 3                            # max differing bits (out of 64) to call two images "near-duplicates"
# ──────────────────────────────────────────────────────────

if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
    from google.colab import drive
    drive.mount(DRIVE_ROOT)

RUN_DIR  = f"{DRIVE_ROOT}/MyDrive/brain_tumor_checkpoints/{RUN_NAME}"
PRED_CSV = f"{RUN_DIR}/gradcam/test_predictions.csv"
SPLIT_JS = f"{RUN_DIR}/split_indices.json"
OUT_DIR  = f"{RUN_DIR}/analysis"
os.makedirs(OUT_DIR, exist_ok=True)
for p in [TRAIN_DIR, TEST_DIR, PRED_CSV, SPLIT_JS]:
    assert os.path.exists(p), f"Missing: {p}"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# ───────────────── perceptual hash (dHash, 64 bits) ─────────────────
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def dhash(path):
    im = Image.open(path).convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())      # 8 bytes

def hash_all(paths, desc):
    return np.stack([dhash(p) for p in tqdm(paths, desc=desc)])

def nearest(A, B, same_set=False, earlier_only=False, chunk=128):
    """For each row of A: smallest Hamming distance to any row of B (and which row)."""
    n = len(A)
    dmin = np.full(n, 99, dtype=np.int32)
    arg  = np.full(n, -1, dtype=np.int32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = POP[A[s:e, None, :] ^ B[None, :, :]].sum(-1).astype(np.int32)
        if same_set:
            rows = np.arange(s, e)[:, None]
            cols = np.arange(len(B))[None, :]
            d[(cols >= rows) if earlier_only else (cols == rows)] = 99
        dmin[s:e] = d.min(1)
        arg[s:e]  = d.argmin(1)
    return dmin, arg

# ───────────────────── load file lists + hashes ─────────────────────
train_full = datasets.ImageFolder(TRAIN_DIR)      # no transform: only lists files
test_full  = datasets.ImageFolder(TEST_DIR)
assert train_full.classes == CLASS_NAMES and test_full.classes == CLASS_NAMES

train_paths  = np.array([s[0] for s in train_full.samples])
train_labels = np.array([s[1] for s in train_full.samples])
test_paths   = np.array([s[0] for s in test_full.samples])
test_labels  = np.array([s[1] for s in test_full.samples])

sp = json.load(open(SPLIT_JS))
tr_idx, va_idx = np.array(sp["train_idx"]), np.array(sp["val_idx"])

H_train = hash_all(train_paths, "hash Training")
H_test  = hash_all(test_paths,  "hash Testing ")

# ───────────────────── (a) DUPLICATE CHECKS ─────────────────────
print("\n" + "=" * 60 + "\n(a) DUPLICATE / LEAKAGE CHECK\n" + "=" * 60)
print(f"'identical' = hash distance 0 | 'near-duplicate' = distance <= {NEAR_T} of 64 bits")

# 1) Test vs Training  (this is real leakage)
d_tt, a_tt = nearest(H_test, H_train)
leak_exact = d_tt == 0
leak_near  = d_tt <= NEAR_T
label_conflict = leak_near & (train_labels[a_tt] != test_labels)
print(f"\nTEST images that also appear in TRAINING:")
print(f"  identical      : {leak_exact.sum()} / {len(test_paths)}")
print(f"  near-duplicate : {leak_near.sum()} / {len(test_paths)}")
print(f"  ...of those, with a DIFFERENT label than the training copy: {label_conflict.sum()}")

# 2) Duplicates inside the Test set
d_ts, a_ts = nearest(H_test, H_test, same_set=True, earlier_only=True)
dup_in_test = d_ts <= NEAR_T
print(f"\nTEST images that repeat an earlier test image: {dup_in_test.sum()} / {len(test_paths)}")

# 3) Validation vs training part (could explain the high validation score)
H_tr_part, H_va_part = H_train[tr_idx], H_train[va_idx]
d_vt, _ = nearest(H_va_part, H_tr_part)
print(f"\nVALIDATION images that also appear in the TRAIN part: "
      f"{(d_vt <= NEAR_T).sum()} / {len(va_idx)}  "
      f"({(d_vt <= NEAR_T).mean()*100:.1f}%)")

# 4) Duplicates inside Training overall
d_ti, _ = nearest(H_train, H_train, same_set=True, earlier_only=True)
print(f"TRAINING images that repeat an earlier training image: {(d_ti <= NEAR_T).sum()} / {len(train_paths)}")

# Save list of flagged test images
flag = pd.DataFrame({
    "test_path": test_paths,
    "true": [CLASS_NAMES[i] for i in test_labels],
    "leak_into_train": leak_near,
    "nearest_train_path": train_paths[a_tt],
    "train_label": [CLASS_NAMES[i] for i in train_labels[a_tt]],
    "hash_distance": d_tt,
    "duplicate_within_test": dup_in_test,
})
flag.to_csv(f"{OUT_DIR}/test_duplicate_flags.csv", index=False)

# ───────────────── accuracy after cleaning the test set ─────────────────
pred = pd.read_csv(PRED_CSV)
df = pred.merge(flag[["test_path", "leak_into_train", "duplicate_within_test"]],
                left_on="path", right_on="test_path", how="left")
assert df["leak_into_train"].notna().all(), "Paths in predictions CSV do not match the Testing folder"

def acc(d): return d["correct"].mean() * 100

clean = df[(~df.leak_into_train) & (~df.duplicate_within_test)]
print("\nTest accuracy (single pass, no TTA):")
print(f"  all test images                         : {acc(df):6.2f}%   (n={len(df)})")
print(f"  without images leaked from Training     : {acc(df[~df.leak_into_train]):6.2f}%   (n={(~df.leak_into_train).sum()})")
print(f"  without leaked AND repeated-in-test     : {acc(clean):6.2f}%   (n={len(clean)})")
print("\nPer-class recall on the cleaned test set:")
for c in CLASS_NAMES:
    sub = clean[clean.true == c]
    print(f"  {c:<11}: {sub.correct.mean()*100:6.2f}%   (n={len(sub)})")

# ───────────────── (b) CALIBRATION (on the cleaned test set) ─────────────────
print("\n" + "=" * 60 + "\n(b) CALIBRATION (cleaned test set)\n" + "=" * 60)
conf = clean.confidence.values
corr = clean.correct.values.astype(float)
bins = np.linspace(0.25, 1.0, 16)           # 4 classes -> confidence is never below 0.25
ece, bx, by, bn = 0.0, [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (conf > lo) & (conf <= hi)
    if m.sum() == 0:
        continue
    ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    bx.append(conf[m].mean()); by.append(corr[m].mean()); bn.append(m.sum())
print(f"ECE (expected calibration error): {ece:.4f}")
print(f"Mean confidence when correct: {conf[corr == 1].mean():.3f} | when wrong: {conf[corr == 0].mean():.3f}")

plt.figure(figsize=(5.5, 5.5))
plt.plot([0, 1], [0, 1], "k--", label="perfect calibration")
plt.plot(bx, by, "o-", color="#2c7be5", label=f"model (ECE={ece:.3f})")
plt.xlabel("Confidence"); plt.ylabel("Actual accuracy")
plt.title("Reliability diagram"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/reliability_diagram.png", dpi=150); plt.show()

# ───────────────── (c) ABSTAIN WHEN UNSURE ─────────────────
print("\n" + "=" * 60 + "\n(c) 'ABSTAIN WHEN UNSURE' (cleaned test set)\n" + "=" * 60)
rows = []
for t in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    keep = clean[clean.confidence >= t]
    wrong = keep[~keep.correct]
    rows.append({
        "threshold": t,
        "coverage_%": round(len(keep) / len(clean) * 100, 1),
        "accuracy_on_accepted_%": round(acc(keep), 2) if len(keep) else np.nan,
        "errors_left": len(wrong),
        "glioma_missed_as_notumor": int(((wrong.true == "glioma") & (wrong.pred == "notumor")).sum()),
    })
sel = pd.DataFrame(rows)
print(sel.to_string(index=False))
sel.to_csv(f"{OUT_DIR}/abstain_table.csv", index=False)

plt.figure(figsize=(6, 4.5))
plt.plot(sel["coverage_%"], sel["accuracy_on_accepted_%"], "o-", color="#2ca25f")
for _, r in sel.iterrows():
    plt.annotate(f"{r.threshold:g}", (r["coverage_%"], r["accuracy_on_accepted_%"]),
                 textcoords="offset points", xytext=(4, 4), fontsize=8)
plt.xlabel("Coverage (% of cases the model answers)")
plt.ylabel("Accuracy on answered cases (%)")
plt.title("Abstaining on low-confidence cases"); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/abstain_curve.png", dpi=150); plt.show()

summary = {
    "test_in_train_identical": int(leak_exact.sum()),
    "test_in_train_near": int(leak_near.sum()),
    "test_label_conflicts_with_train": int(label_conflict.sum()),
    "test_repeats_inside_test": int(dup_in_test.sum()),
    "val_in_train_part_near": int((d_vt <= NEAR_T).sum()),
    "train_repeats_inside_train": int((d_ti <= NEAR_T).sum()),
    "acc_all_test": float(acc(df)), "acc_clean_test": float(acc(clean)), "n_clean_test": int(len(clean)),
    "ece_clean_test": float(ece),
}
json.dump(summary, open(f"{OUT_DIR}/analysis_summary.json", "w"), indent=2)
print(f"\n✓ Everything saved in: {OUT_DIR}")
