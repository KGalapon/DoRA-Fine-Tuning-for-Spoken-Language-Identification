from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent 
DATASETS_DIR = BASE_DIR / "datasets_files"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


# audio
TARGET_SR = 16000
# training
NUM_EPOCHS = 15
LR = 3e-4
BATCH_SIZE = 64
SPEECH_CUTOFF = 10
EARLY_STOPPING = 5
DEVICE = 'cuda'
NUM_CLASSES = 2
WEIGHT_DECAY = 0
LABEL_SMOOTHING = 0
MIN_DELTA = 0.002
SEEDS = [42,8,6,39,72,86]

#ADAPTER
RANK = 16
ALPHA = 32