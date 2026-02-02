import os
import ast
import torch
import numpy as np
import pandas as pd
import logging
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import DistilBertTokenizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, classification_report
from skmultilearn.model_selection import iterative_train_test_split
from tqdm import tqdm

# Import model and dataset
from main import MultimodalClassifier, MultimodalBookDataset

# =========================
# CONFIGURATION
# =========================
CSV_PATH = r"D:\Islington College Files\Masters\Neural Network\NeuralNetworkProject\Multimodal-Book-Genre-Classification\Data\cleaned_multimodal_data.csv"
IMG_DIR = r"D:\Islington College Files\Masters\Neural Network\NeuralNetworkProject\Multimodal-Book-Genre-Classification\Data\book_images"
MODEL_PATH = "models/best_model_finetuned.pth"
SAVE_PATH = "models/optimized_thresholds.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOGGING SETUP
# =========================
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/threshold_optimization.log", mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# =========================
# MAIN FUNCTION
# =========================
def main():
    logger.info(f"Starting threshold optimization | Device: {DEVICE}")

    # 1. Load dataset and labels
    df = pd.read_csv(CSV_PATH)
    df["Genres"] = df["Genres"].apply(ast.literal_eval)

    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(df["Genres"])

    # 2. Reconstruct validation split (same logic as training)
    X = df.index.values.reshape(-1, 1)
    _, _, X_val, _ = iterative_train_test_split(X, y, test_size=0.2)
    val_df = df.iloc[X_val.flatten()]

    logger.info(f"Validation samples loaded: {len(val_df)}")

    # 3. Validation DataLoader
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_dataset = MultimodalBookDataset(val_df, IMG_DIR, tokenizer, mlb, val_tf)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # 4. Load trained model
    model = MultimodalClassifier(len(mlb.classes_)).to(DEVICE)

    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        logger.info("Trained model loaded successfully.")
    else:
        logger.error(f"Model file not found: {MODEL_PATH}")
        return

    model.eval()

    # 5. Collect prediction probabilities
    logger.info("Step 1/2: Extracting prediction probabilities.")

    all_probs = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Inference"):
            outputs = model(
                batch["ids"].to(DEVICE),
                batch["mask"].to(DEVICE),
                batch["image"].to(DEVICE)
            )
            all_probs.append(torch.sigmoid(outputs).cpu().numpy())
            all_targets.append(batch["targets"].numpy())

    probs = np.vstack(all_probs)
    targets = np.vstack(all_targets)

    # 6. Threshold optimization per genre
    logger.info("Step 2/2: Optimizing thresholds per genre.")

    best_thresholds = []

    for i, genre in enumerate(mlb.classes_):
        best_f1 = 0.0
        best_t = 0.3  # default threshold

        for t in np.linspace(0.01, 0.85, 100):
            preds = (probs[:, i] > t).astype(int)
            score = f1_score(targets[:, i], preds, zero_division=0)

            if score > best_f1:
                best_f1 = score
                best_t = t

        best_thresholds.append(best_t)
        logger.info(f"Optimized threshold for '{genre}': {best_t:.3f}")

    # 7. Save thresholds
    thresh_df = pd.DataFrame({
        "Genre": mlb.classes_,
        "Threshold": best_thresholds
    })
    thresh_df.to_csv(SAVE_PATH, index=False)
    logger.info(f"Optimized thresholds saved to: {SAVE_PATH}")

    # 8. Final evaluation using optimized thresholds
    final_preds = np.zeros_like(probs)
    for i, t in enumerate(best_thresholds):
        final_preds[:, i] = (probs[:, i] > t).astype(int)

    final_f1 = f1_score(targets, final_preds, average="micro")

    logger.info("=" * 45)
    logger.info(f"FINAL OPTIMIZED MICRO-F1 SCORE: {final_f1:.4f}")
    logger.info("=" * 45)

    logger.info("Detailed classification report:")
    logger.info("\n" + classification_report(
        targets,
        final_preds,
        target_names=mlb.classes_,
        zero_division=0
    ))

    logger.info("Threshold optimization completed successfully.")

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    main()
