"""
STEP 7: Calibration + "abstain when unsure" rule for the CLEAN model.

Uses only the CSVs saved by Step 6b (no model, no dataset, no GPU needed; runs in seconds):
    <run folder>/val_predictions.csv
    <run folder>/test_predictions.csv

Rules of the game (so the result is honest):
  - The abstain threshold is CHOSEN on the validation set only.
  - The test set is looked at ONCE, to report how the chosen rule performs.
  - Do not go back and re-tune after seeing the test numbers.

Outputs go to  <run folder>/analysis_clean/  (including abstain_config.json for the agent).
"""
import os, json, numpy as np, pandas as pd
import matplotlib.pyplot as plt

# ───────────────────────── CONFIG ─────────────────────────
RUN_NAME         = "convnext_clean_seed42"
DRIVE_ROOT       = "/drive"           # use "/content/drive" if that is where you mounted
TARGET_ACC       = 0.99               # we want >= 99% accuracy on the cases the model answers (on validation)
NOTUMOR_MIN_CONF = 0.95               # safety guard: a "no tumor" answer needs at least this confidence
GRID             = [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
# ──────────────────────────────────────────────────────────

if not os.path.exists(f"{DRIVE_ROOT}/MyDrive"):
    from google.colab import drive
    drive.mount(DRIVE_ROOT)

RUN_DIR = f"{DRIVE_ROOT}/MyDrive/brain_tumor_checkpoints/{RUN_NAME}"
OUT_DIR = f"{RUN_DIR}/analysis_clean"
os.makedirs(OUT_DIR, exist_ok=True)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
PCOLS = [f"p_{c}" for c in CLASS_NAMES]

val  = pd.read_csv(f"{RUN_DIR}/val_predictions.csv")
test = pd.read_csv(f"{RUN_DIR}/test_predictions.csv")
print(f"validation: {len(val)} images | test: {len(test)} images")
print(f"accuracy  -> validation {val.correct.mean()*100:.2f}% | test {test.correct.mean()*100:.2f}%")

# ───────────────────── (1) CALIBRATION ─────────────────────
def ece_and_bins(df, n_bins=10):
    conf, corr = df.confidence.values, df.correct.values.astype(float)
    edges = np.linspace(0.25, 1.0, n_bins + 1)       # 4 classes -> confidence >= 0.25
    ece, pts = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
            pts.append((conf[m].mean(), corr[m].mean(), int(m.sum())))
    return ece, pts

def nll(df, T=1.0):
    logp = np.log(np.clip(df[PCOLS].values, 1e-12, 1.0)) / T      # log-probs = logits up to a constant
    logp = logp - np.log(np.exp(logp).sum(1, keepdims=True))
    y = df.true.map({c: i for i, c in enumerate(CLASS_NAMES)}).values
    return -logp[np.arange(len(df)), y].mean()

print("\n" + "=" * 60 + "\n(1) CALIBRATION\n" + "=" * 60)
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (name, df) in zip(axes, [("validation", val), ("test", test)]):
    e, pts = ece_and_bins(df)
    print(f"{name:<10}: ECE = {e:.4f} | NLL = {nll(df):.4f} | "
          f"mean confidence correct {df[df.correct].confidence.mean():.3f} / wrong {df[~df.correct].confidence.mean():.3f}")
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color="#2c7be5", label=f"ECE={e:.3f}")
    for x, y, n in pts:
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(3, -10), fontsize=7)
    ax.set_title(f"Reliability: {name} (numbers = images per bin)")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Actual accuracy"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/reliability_val_test.png", dpi=150); plt.show()

# temperature scaling: diagnostic only (fit on validation, check on test)
Ts = np.linspace(0.3, 3.0, 271)
T_best = Ts[np.argmin([nll(val, T) for T in Ts])]
print(f"\nTemperature scaling (diagnostic): best T on validation = {T_best:.2f}")
print(f"  test NLL: {nll(test):.4f} (before)  ->  {nll(test, T_best):.4f} (after)")
print("  T<1 would mean validation made the model look UNDER-confident; T>1 means over-confident.")
print("  (Not used below. We keep the raw probabilities.)")

# ───────────────────── (2) ABSTAIN POLICIES ─────────────────────
def run_policy(df, thr, nt_guard=0.0):
    accept = (df.confidence >= thr) & ~((df.pred == "notumor") & (df.confidence < nt_guard))
    kept, referred = df[accept], df[~accept]
    return {
        "coverage_%": round(accept.mean() * 100, 1),
        "acc_on_answered_%": round(kept.correct.mean() * 100, 2) if len(kept) else np.nan,
        "errors_left": int((~kept.correct).sum()),
        "tumor_missed_as_notumor": int(((kept.true != "notumor") & (kept.pred == "notumor")).sum()),
        "referred": len(referred),
        "referred_that_were_wrong_%": round((~referred.correct).mean() * 100, 1) if len(referred) else np.nan,
    }

print("\n" + "=" * 60 + "\n(2) GLOBAL THRESHOLD: validation vs test side by side\n" + "=" * 60)
print("(For information. Only the VALIDATION columns are used to choose the threshold.)\n")
rows = []
for t in GRID:
    v, s = run_policy(val, t), run_policy(test, t)
    rows.append({"threshold": t,
                 "val_cov_%": v["coverage_%"], "val_acc_%": v["acc_on_answered_%"],
                 "test_cov_%": s["coverage_%"], "test_acc_%": s["acc_on_answered_%"],
                 "test_tumor_missed": s["tumor_missed_as_notumor"]})
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(f"{OUT_DIR}/threshold_table_val_vs_test.csv", index=False)

# choose threshold on VALIDATION ONLY
ok = [t for t in GRID if run_policy(val, t)["acc_on_answered_%"] >= TARGET_ACC * 100]
THR = min(ok) if ok else max(GRID)
print(f"\n✓ Threshold chosen on validation (smallest with >= {TARGET_ACC*100:.0f}% accuracy on answered cases): {THR}")
if not ok:
    print("  (no threshold reached the target on validation, so the largest one was used)")

json.dump({"global_threshold": THR, "notumor_min_conf": NOTUMOR_MIN_CONF,
           "chosen_on": "validation", "target_accuracy_on_answered": TARGET_ACC,
           "classes": CLASS_NAMES, "rule": "answer only if confidence >= global_threshold, and a "
           "'notumor' answer additionally needs confidence >= notumor_min_conf; otherwise refer to a human"},
          open(f"{OUT_DIR}/abstain_config.json", "w"), indent=2)

# ───────────────────── (3) FINAL REPORT ON TEST (once) ─────────────────────
print("\n" + "=" * 60 + "\n(3) FINAL RESULT ON THE TEST SET (reported once)\n" + "=" * 60)
final = pd.DataFrame({
    "no abstaining":                       run_policy(test, 0.0),
    f"threshold {THR}":                    run_policy(test, THR),
    f"threshold {THR} + no-tumor guard {NOTUMOR_MIN_CONF}": run_policy(test, THR, NOTUMOR_MIN_CONF),
}).T
print(final.to_string())
final.to_csv(f"{OUT_DIR}/final_abstain_test.csv")

# coverage / accuracy curve, validation vs test
plt.figure(figsize=(6.5, 5))
for name, df, col in [("validation", val, "#2ca25f"), ("test", test, "#e34a33")]:
    pts = [(run_policy(df, t)["coverage_%"], run_policy(df, t)["acc_on_answered_%"]) for t in GRID]
    plt.plot(*zip(*pts), "o-", color=col, label=name)
plt.axhline(TARGET_ACC * 100, color="gray", ls=":", label="target")
plt.xlabel("Coverage (% of cases the model answers)"); plt.ylabel("Accuracy on answered cases (%)")
plt.title("Abstaining on low-confidence cases"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/abstain_curve_val_vs_test.png", dpi=150); plt.show()

print(f"\n✓ Saved in: {OUT_DIR}  (abstain_config.json is what the agent will use)")
