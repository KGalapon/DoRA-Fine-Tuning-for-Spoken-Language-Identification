import sys
from pathlib import Path
import pathlib
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import BASE_DIR, DATASETS_DIR, RESULTS_DIR, NUM_EPOCHS, BATCH_SIZE, SPEECH_CUTOFF, EARLY_STOPPING, DEVICE, LR, NUM_CLASSES, WEIGHT_DECAY, LABEL_SMOOTHING, MIN_DELTA
from datasets_files.datasetclass import SpeechDataset
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch
import psutil, os
from train_logger import logger
from evaluate import evaluation
import time
import torchaudio.transforms as T
import pandas as pd


MB = 1024 ** 2


def train_model(model, seed, model_name, speech_type, logger, use_aug=True,
                lr=LR, batch_size=BATCH_SIZE, num_epochs=NUM_EPOCHS,
                patience=EARLY_STOPPING, keep_last=False):

    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)

    model = model.to(DEVICE)

    train_set = DataLoader(SpeechDataset(speech_type, "train"), batch_size=batch_size, shuffle=True, generator=gen)
    val_set = DataLoader(SpeechDataset(speech_type, 'val'), batch_size=batch_size)
    test_set = DataLoader(SpeechDataset(speech_type, 'test'), batch_size=batch_size)

    print(f"steps/epoch: {len(train_set)} | batch_size: {batch_size} | lr: {lr}")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    eval_criterion = nn.CrossEntropyLoss()

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0, "No trainable parameters: check requires_grad / adapter insertion"
    print(f"trainable params: {sum(p.numel() for p in trainable):,}")
    optimizer = optim.Adam(trainable, lr=lr, weight_decay=WEIGHT_DECAY)

    early_stopping_cnter = 0
    current_best_f1 = -np.inf

    folder = f'run_{model_name}_{speech_type}_{seed}'
    log = logger(folder, RESULTS_DIR)
    log.save()

    MODEL_FOLDER = Path(folder)
    CHECKPOINT_DIR = Path(RESULTS_DIR) / MODEL_FOLDER / Path('checkpoints/')
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    process = psutil.Process(os.getpid())

    aug = nn.Sequential(T.FrequencyMasking(24), T.TimeMasking(40)).to(DEVICE)

    for epoch in range(num_epochs):

        model.train()
        train_loss_sum, n_train = 0, 0

        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()

        if use_cuda:
            torch.cuda.reset_peak_memory_stats()

        n_train = 0
        for batch_idx, (data, targets) in enumerate(train_set):

            data = data.to(DEVICE)
            if use_aug:
                data = aug(data)
            targets = targets.to(DEVICE)

            n_train += data.size(0)

            logits = model(data)
            train_loss = criterion(logits, targets)

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

            train_loss_sum += train_loss.item() * data.size(0)

        current_epoch = epoch + 1
        train_loss = train_loss_sum / n_train

        val_eval = evaluation(model, val_set, eval_criterion, NUM_CLASSES)

        val_loss = val_eval['loss']
        val_acc = val_eval['acc']
        val_macro_f1 = val_eval['macro_f1']
        val_weighted_f1 = val_eval['weighted_f1']

        if use_cuda:
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - start

        peak = torch.cuda.max_memory_allocated() / MB if use_cuda else 0.0
        ram_mb = process.memory_info().rss / MB

        update_dict = {
            'epoch': [current_epoch],
            'train_loss': [train_loss],
            'val_loss': [val_loss],
            'val_acc': [val_acc],
            'val_macro_f1': [val_macro_f1],
            'val_weighted_f1': [val_weighted_f1],
            's/epoch': [epoch_time],
            'lr': [lr],
            'batch_size': [batch_size],
            'vram_use': [peak],
            'ram_use': [ram_mb]
        }

        log.update(update_dict)

        isbest = val_macro_f1 > current_best_f1 + MIN_DELTA

        print(
            f"Epoch {current_epoch}/{num_epochs} | "
            f"train {train_loss:.4f} | val {val_loss:.4f} | "
            f"acc {val_acc:.3f} | macro-F1 {val_macro_f1:.3f} | "
            f"{epoch_time:.1f}s | VRAM {peak:.0f}MB | RAM {ram_mb:.0f}MB"
            f"{' | * best' if (isbest and not keep_last) else ''}"
        )

        if keep_last:
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best.pt")
        elif isbest:
            current_best_f1 = val_macro_f1
            early_stopping_cnter = 0
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best.pt")
        else:
            early_stopping_cnter += 1
            if early_stopping_cnter >= patience:
                print(f"Early stopping at epoch {current_epoch} (best val macro-F1 {current_best_f1:.4f})")
                break

    state = torch.load(CHECKPOINT_DIR / "best.pt", map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    test_metrics = evaluation(model, test_set, eval_criterion, NUM_CLASSES)

    print(
        f"test loss {test_metrics['loss']:.4f} | "
        f"acc {test_metrics['acc']:.4f} | macro-F1 {test_metrics['macro_f1']:.4f} | "
        f"weighted-F1 {test_metrics['weighted_f1']:.4f} |"
    )

    pd.DataFrame([test_metrics]).to_csv(CHECKPOINT_DIR / "test_metrics.csv", index=False)
    return test_metrics