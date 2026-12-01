"""
Confusion matrices on the PLD spontaneous TEST set for all six models, seed 86.

Run this as a notebook cell (after the cell that defines `spon_test`, and after
your imports of CNN / DoRA), or as a script if you import those objects at the top.

Lines marked  # <-- ADAPT  depend on code I can't see (CNN.py, DoRA.py).
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

SEED = 86
RESULTS_DIR = "results"
CLASS_NAMES = ["Filipino", "Cebuano"]   # <-- ADAPT: must match your label ids (0, 1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# 1. Model builders. Each must return a model with the SAME architecture
#    (including adapters) that was used in training, so best.pt loads cleanly.
# ---------------------------------------------------------------------------
def build_plain_cnn():
    return CNN()                                   # <-- ADAPT: your CNN class / args

def build_dora_linear():
    return make_cnn_dora_linear_v2(CNN())          # <-- ADAPT: your DoRA wrapper for FC layers

def build_dora_conv():
    return make_cnn_dora_conv_v2_nohead(CNN())     # <-- ADAPT: DoRA on conv layers only

def build_dora_both():
    return make_cnn_dora_conv_linear_v2(CNN())     # <-- ADAPT: DoRA on conv + FC

# label -> (builder, run folder name WITHOUT the seed suffix)
# <-- ADAPT folder names to match your results/ directory exactly.
MODELS = {
    "B1: Source (no adaptation)": (build_plain_cnn,   "run_CNN_only_read"),
    "B2: Scratch on PLD":         (build_plain_cnn,   "run_CNN_scratch_spontaneous"),
    "B3: Full fine-tuning":       (build_plain_cnn,   "run_CNN_fullft_v2_spontaneous"),
    "DoRA-FC":                    (build_dora_linear, "run_CNN_DoRALinear_v2_spontaneous"),
    "DoRA-Conv":                  (build_dora_conv,   "run_CNN_DoRAConv_v2_nohead_spontaneous"),
    "DoRA-Both":                  (build_dora_both,   "run_CNN_DoRAConvLinear_v2_spontaneous"),
}

# Test macro-F1 from your Appendix table (seed 86), used as a sanity check.
EXPECTED_F1 = {
    "B1: Source (no adaptation)": 0.392,
    "B2: Scratch on PLD":         0.404,
    "B3: Full fine-tuning":       0.958,
    "DoRA-FC":                    0.524,
    "DoRA-Conv":                  0.663,
    "DoRA-Both":                  0.920,
}

# ---------------------------------------------------------------------------
# 2. Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader):
    model.eval().to(device)
    ys, ps = [], []
    for x, y in loader:                            # <-- ADAPT if your dataset yields something else
        logits = model(x.to(device))
        ps.append(logits.argmax(dim=1).cpu())
        ys.append(y.cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()

def load_checkpoint(model, path):
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict):                     # handle common wrapper formats
        for k in ("model_state_dict", "state_dict", "model"):
            if k in ckpt:
                ckpt = ckpt[k]
                break
    model.load_state_dict(ckpt)
    return model

# ---------------------------------------------------------------------------
# 3. Run all models and plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, (label, (builder, folder)) in zip(axes.ravel(), MODELS.items()):
    ckpt_path = os.path.join(RESULTS_DIR, f"{folder}_{SEED}", "checkpoints", "best.pt")
    model = load_checkpoint(builder(), ckpt_path)
    y_true, y_pred = predict(model, spon_test)     # spon_test from your notebook

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    f1 = f1_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)
    flag = "" if abs(f1 - EXPECTED_F1[label]) < 0.005 else "  (!! differs from appendix)"
    print(f"{label:28s} macro-F1={f1:.3f} acc={acc:.3f} expected F1={EXPECTED_F1[label]:.3f}{flag}")

    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks([0, 1]); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{label}\nmacro-F1 = {f1:.3f}", fontsize=10)

fig.suptitle(f"PLD spontaneous test set (56 clips), seed {SEED}", fontsize=13)
fig.tight_layout()
fig.savefig(f"confusion_matrices_seed{SEED}.png", dpi=200, bbox_inches="tight")
plt.show()