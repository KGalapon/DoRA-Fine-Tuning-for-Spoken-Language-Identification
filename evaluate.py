import torch
import sys
from pathlib import Path
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import BASE_DIR, DATASETS_DIR, RESULTS_DIR, NUM_EPOCHS, BATCH_SIZE, SPEECH_CUTOFF, EARLY_STOPPING, DEVICE, LR


def evaluation(model, loader, criterion, num_classes):
    model = model.to(DEVICE)
    model.eval()

    acc_metric = MulticlassAccuracy(num_classes=num_classes, average="micro").to(DEVICE)
    macro_f1 = MulticlassF1Score(num_classes=num_classes, average="macro").to(DEVICE)
    weighted_f1 = MulticlassF1Score(num_classes=num_classes, average="weighted").to(DEVICE)

    total_loss, n = 0.0, 0
    with torch.no_grad():
        for data, targets in loader:
            data, targets = data.to(DEVICE), targets.to(DEVICE)
            logits = model(data)
            loss = criterion(logits, targets)

            total_loss += loss.item() * data.size(0)
            n += data.size(0)

            preds = logits.argmax(dim=1)
            labels = targets.argmax(dim=1) if targets.ndim > 1 else targets  # one-hot or class indices

            acc_metric.update(preds, labels)
            macro_f1.update(preds, labels)
            weighted_f1.update(preds, labels)

    return {
        "loss": total_loss / n,
        "acc": acc_metric.compute().item(),
        "macro_f1": macro_f1.compute().item(),
        "weighted_f1": weighted_f1.compute().item(),
    }

