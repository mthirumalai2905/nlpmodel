import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification, get_scheduler
from datasets import Dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ===== Load Data =====
train_df = pd.read_csv("train.csv")  # change path if local
test_df = pd.read_csv("test.csv")

# Train/Validation split
train_texts, val_texts, train_labels, val_labels = train_test_split(
    train_df["text"].tolist(),
    train_df["target"].tolist(),
    test_size=0.1,
    random_state=42
)

# ===== Tokenizer =====
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize_fn(texts):
    return tokenizer(texts, padding="max_length", truncation=True, max_length=64)

train_encodings = tokenize_fn(train_texts)
val_encodings = tokenize_fn(val_texts)
test_encodings = tokenize_fn(test_df["text"].tolist())

# ===== Create HF Dataset =====
train_dataset = Dataset.from_dict({**train_encodings, "labels": train_labels})
val_dataset = Dataset.from_dict({**val_encodings, "labels": val_labels})
test_dataset = Dataset.from_dict(test_encodings)

# Convert to torch tensors
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])

# ===== Model Setup =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
model.to(device)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)
test_loader = DataLoader(test_dataset, batch_size=16)

# Optimizer & Scheduler
optimizer = AdamW(model.parameters(), lr=2e-5)
num_training_steps = len(train_loader) * 3  # 3 epochs
lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps
)

# ===== Training =====
progress_bar = tqdm(range(num_training_steps))
model.train()
for epoch in range(3):
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)

# ===== Validation =====
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        preds = torch.argmax(outputs.logits, dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total += len(batch["labels"])
print(f"Validation Accuracy: {correct / total:.4f}")

# ===== Prediction =====
preds_list = []
model.eval()
with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        preds = torch.argmax(outputs.logits, dim=-1)
        preds_list.extend(preds.cpu().numpy())

# ===== Submission File =====
submission = pd.DataFrame({
    "id": test_df["id"],
    "target": preds_list
})
submission.to_csv("submission.csv", index=False)
print("✅ Submission file created!")
