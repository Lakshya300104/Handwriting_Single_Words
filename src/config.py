# ========== BASIC PATHS ==========
DATASET_DIR = "./dataset"
TRAIN_CSV = "./written_name_train_v2.csv"
VAL_CSV   = "./written_name_validation_v2.csv"
TEST_CSV  = "./written_name_test_v2.csv"

TRAIN_IMG_DIR = f"{DATASET_DIR}/train_v2/train"
VAL_IMG_DIR   = f"{DATASET_DIR}/validation_v2/validation"
TEST_IMG_DIR  = f"{DATASET_DIR}/test_v2/test"

# ========== MODEL / TRAINING ==========
IMG_HEIGHT = 32          # fixed input height
BATCH_SIZE = 8           # can increase later
NUM_WORKERS = 4          # for dataloader threading
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

# ========== CHARACTER SET ==========
# All possible characters in labels (+ CTC blank added automatically)
CHARSET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
NUM_CLASSES = len(CHARSET) + 1  # +1 for CTC blank

# ========== CHECKPOINTS / LOGS ==========
CHECKPOINT_DIR = "./outputs/checkpoints"
LOG_DIR = "./outputs/logs"
RESULTS_DIR = "./outputs/results"

SEED = 42
