import numpy as np

P = "dataset/processed/PEMS04_protocol"
raw = np.load(f"{P}/full_series_raw.npy")  # [T, N, C] denormalized
targets = np.load(f"{P}/test_targets.npy")  # [num, 12, N] denormalized
anchors = np.load(f"{P}/test_anchors.npy")  # [num] anchor indices
ch = 0  # flow channel, per protocol

print(
    "raw shape:",
    raw.shape,
    "| targets shape:",
    targets.shape,
    "| n_anchors:",
    len(anchors),
)

# Take one test sample and check what each horizon index maps to in the raw series.
i = 0
a = int(anchors[i])
print(f"\nUsing test sample {i}, anchor index a = {a}")
print(
    "Question: is targets[i, 0] == raw[a] (first future step, t+1)?  or raw[a-1]? or raw[a+11]?\n"
)

# Compare targets[i, h] against raw[a + h] for h = 0..11
raw_slice = raw[a : a + 12, :, ch]  # [12, N]  assuming h=0 -> raw[a]
match = np.allclose(targets[i, :, :], raw_slice)
print(f"targets[i] == raw[a : a+12]  ->  {match}")
print("  If True: h=0 corresponds to raw[a]. Now determine what raw[a] means in time:")
print(
    f"    anchor a={a}; the INPUT window ended at a-1, so raw[a] is the FIRST step AFTER the input = t+1 (5 min ahead)."
)
print(
    "    => index 0 = 15min? NO. index 0 = 5min (t+1). Then step 3(->idx2)=15min, idx5=30min, idx11=60min. CONVENTION CORRECT.\n"
)

# Safety: also test the off-by-one alternatives so a False above tells you which convention IS used
for shift, label in [
    (-1, "raw[a-1 : a+11]  (h=0 -> t, i.e. last input step — WRONG)"),
    (1, "raw[a+1 : a+13]  (h=0 -> t+2 — shifted)"),
]:
    try:
        alt = raw[a + shift : a + shift + 12, :, ch]
        if alt.shape[0] == 12:
            print(f"  alt check {label}: {np.allclose(targets[i], alt)}")
    except Exception as e:
        print(f"  alt check {label}: skipped ({e})")

# Cross-check on a second sample to be sure it's consistent
i2 = len(anchors) // 2
a2 = int(anchors[i2])
print(
    f"\nConsistency on sample {i2} (anchor {a2}): targets == raw[a2:a2+12] -> "
    f"{np.allclose(targets[i2, :, :], raw[a2 : a2 + 12, :, ch])}"
)
