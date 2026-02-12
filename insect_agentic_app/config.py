import os
import torch

# =====================================================
# DEVICE CONFIGURATION
# =====================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================
# PROJECT ROOT
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================
# DATASET CONFIG (EXTERNAL - NOT INSIDE PROJECT)
# =====================================================
DATASET_PATH = r"C:\Users\jinda\Music\AI_PROJECT\insect_dataset"

# =====================================================
# TRAINING PARAMETERS
# =====================================================
IMAGE_SIZE = 300          # Higher resolution for small insects
BATCH_SIZE = 16           # Safer for RTX 3050 VRAM
NUM_EPOCHS = 15
LEARNING_RATE = 3e-4
NUM_WORKERS = 2           # Windows safe value

# =====================================================
# MODEL SAVE PATHS
# =====================================================
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "insect_model.pth")
EMBEDDINGS_PATH = os.path.join(MODEL_DIR, "embeddings.pkl")

# =====================================================
# AGENT SETTINGS
# =====================================================

# Confidence threshold for decision agent
CONFIDENCE_THRESHOLD = 0.70

# Similarity distance threshold (for unknown detection later)
SIMILARITY_THRESHOLD = 0.65

# Enable or disable certain agents
USE_SIMILARITY_AGENT = True
USE_CONFIDENCE_AGENT = True
USE_EXPLAINABILITY_AGENT = True
USE_KNOWLEDGE_AGENT = True

# =====================================================
# FUTURE DETECTION CONFIG (YOLO Integration Ready)
# =====================================================
ENABLE_DETECTION_STAGE = False

# =====================================================
# RANDOM SEED (Reproducibility)
# =====================================================
SEED = 42
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# =====================================================
# DEBUG MODE
# =====================================================
DEBUG = True

# =====================================================
# PRINT CONFIG SUMMARY (Optional)
# =====================================================
if DEBUG:
    print("========== CONFIGURATION ==========")
    print(f"Device: {DEVICE}")
    print(f"Dataset Path: {DATASET_PATH}")
    print(f"Image Size: {IMAGE_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print("===================================")
