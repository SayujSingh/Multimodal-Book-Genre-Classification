import os
import ast
import time
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, classification_report
from skmultilearn.model_selection import iterative_train_test_split
from tqdm import tqdm

# =========================
# CONFIGURATION
# =========================
CSV_PATH = r"D:\Islington College Files\Masters\Neural Network\NeuralNetworkProject\Multimodal-Book-Genre-Classification\Data\cleaned_multimodal_data.csv"
IMG_DIR = r"D:\Islington College Files\Masters\Neural Network\NeuralNetworkProject\Multimodal-Book-Genre-Classification\Data\book_images"
MODEL_LOAD_PATH = "models/best_model.pth" 

EPOCHS = 15 
BATCH_SIZE = 16 
LR_BACKBONE = 5e-6 
LR_HEAD = 5e-5     
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0  
PIN_MEMORY = torch.cuda.is_available()
EARLY_STOPPING_PATIENCE = 4

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# =========================
# LOGGING SETUP (FIXED)
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/finetuning.log", mode="w", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# =========================
# DATASET CLASS
# =========================
class MultimodalBookDataset(Dataset):
    def __init__(self, df, img_dir, tokenizer, mlb, transform):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.mlb = mlb
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        encoding = self.tokenizer(
            str(row["Description"]),
            max_length=256, 
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        img_path = os.path.join(self.img_dir, str(row["image_file"]))
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (224, 224), color="gray")

        image = self.transform(image)
        labels = torch.tensor(self.mlb.transform([row["Genres"]])[0], dtype=torch.float32)

        return {
            "ids": encoding["input_ids"].squeeze(),
            "mask": encoding["attention_mask"].squeeze(),
            "image": image,
            "targets": labels
        }

# =========================
# MODEL ARCHITECTURE
# =========================
class MultimodalClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.resnet.fc = nn.Identity()
        self.text_model = DistilBertModel.from_pretrained("distilbert-base-uncased")

        # Unfreeze all for fine-tuning
        for param in self.resnet.parameters():
            param.requires_grad = True
        for param in self.text_model.parameters():
            param.requires_grad = True

        self.classifier = nn.Sequential(
            nn.Linear(2048 + 768, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, ids, mask, image):
        img_feat = self.resnet(image)
        txt_feat = self.text_model(ids, mask).last_hidden_state[:, 0, :]
        fused = torch.cat([img_feat, txt_feat], dim=1)
        return self.classifier(fused)

# =========================
# MAIN FUNCTION
# =========================
def main():
    logger.info(f"Starting FINE-TUNING STAGE | Device: {DEVICE}")
    
    # 1. Load Data
    df = pd.read_csv(CSV_PATH)
    df["Genres"] = df["Genres"].apply(ast.literal_eval)
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(df["Genres"])
    
    pos_counts = torch.tensor(y.sum(axis=0), dtype=torch.float32)
    pos_weights = torch.clamp((len(y) - pos_counts) / (pos_counts + 1e-5), max=20.0).to(DEVICE)

    # 2. Split (Keep seed same if possible to avoid train/val leakage)
    X = df.index.values.reshape(-1, 1)
    X_train, y_train, X_val, y_val = iterative_train_test_split(X, y, test_size=0.2)
    train_df, val_df = df.iloc[X_train.flatten()], df.iloc[X_val.flatten()]

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_loader = DataLoader(MultimodalBookDataset(train_df, IMG_DIR, tokenizer, mlb, train_tf), 
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(MultimodalBookDataset(val_df, IMG_DIR, tokenizer, mlb, val_tf), 
                            batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

    # 3. Load Model
    model = MultimodalClassifier(len(mlb.classes_)).to(DEVICE)
    if os.path.exists(MODEL_LOAD_PATH):
        logger.info(f"Loading weights from {MODEL_LOAD_PATH}...")
        model.load_state_dict(torch.load(MODEL_LOAD_PATH, map_location=DEVICE))
    
    # 4. Optimizer & Loss
    optimizer = torch.optim.AdamW([
        {'params': model.resnet.parameters(), 'lr': LR_BACKBONE},
        {'params': model.text_model.parameters(), 'lr': LR_BACKBONE},
        {'params': model.classifier.parameters(), 'lr': LR_HEAD}
    ], weight_decay=0.01)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 5. Training
    best_f1 = 0.36  # Current baseline
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "f1": []}

    for epoch in range(EPOCHS):
        start_time = time.time()
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            optimizer.zero_grad()
            out = model(batch["ids"].to(DEVICE), batch["mask"].to(DEVICE), batch["image"].to(DEVICE))
            loss = criterion(out, batch["targets"].to(DEVICE))
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss, preds, targets = 0, [], []
        with torch.no_grad():
            for batch in val_loader:
                out = model(batch["ids"].to(DEVICE), batch["mask"].to(DEVICE), batch["image"].to(DEVICE))
                val_loss += criterion(out, batch["targets"].to(DEVICE)).item()
                preds.append((torch.sigmoid(out) > 0.3).cpu().numpy())
                targets.append(batch["targets"].numpy())

        preds, targets = np.vstack(preds), np.vstack(targets)
        f1 = f1_score(targets, preds, average="micro")
        scheduler.step()

        history["train_loss"].append(train_loss/len(train_loader))
        history["val_loss"].append(val_loss/len(val_loader))
        history["f1"].append(f1)

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "models/best_model_finetuned.pth")
            epochs_no_improve = 0
            logger.info(f"⭐ Improved F1: {f1:.4f}")
        else:
            epochs_no_improve += 1

        logger.info(f"Epoch {epoch+1} | Loss: {history['train_loss'][-1]:.4f} | F1: {f1:.4f} | Time: {time.time()-start_time:.1f}s")

        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            logger.info("Early stopping triggered.")
            break

    logger.info("Fine-tuning complete.")

if __name__ == "__main__":
    main()