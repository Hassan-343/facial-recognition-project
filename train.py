
import sys
import os
import json
import time
import random
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import DataLoader

sys.path.append("C:/Users/Warai/facial-recognition-project")

import mining
import data
import model
from dataset import my_dataset


# ---------------- SETTINGS ----------------

MODE = ["easy", "semihard", "hard"]

EPOCHS = 50
MARGIN = 0.2
EMBEDDING_SIZE = 128
SEED = 42

if len(sys.argv) < 2:
    raise ValueError("Use: python train.py easy/semihard/hard")

mode = sys.argv[1].lower()

if mode not in MODE:
    raise ValueError("Invalid mode")


# ---------------- SEED ----------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ---------------- LOAD DATA ----------------

X, y, target = data.load_data()

with open(data.project + "/split.json", "r") as f:
    split_data = json.load(f)

train_ids = split_data["train_ids"]
val_ids = split_data["val_ids"]


# ---------------- DATASETS ----------------

train_dataset = my_dataset(X, y, train_ids,fixed=False)
val_dataset = my_dataset(X, y, val_ids,fixed=False)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# ---------------- DEVICE ----------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)


# ---------------- MODEL ----------------

image_arch = model.architecture(
    embedding_size=EMBEDDING_SIZE
).to(device)

optimizer = optim.Adam(
    image_arch.parameters(),
    lr=0.001
)


# ---------------- HISTORY ----------------

history = {
    "train_loss": [],
    "val_loss": [],
    "triplet_accuracy": []
}

start_time = time.time()


# ---------------- TRAINING ----------------

for epoch in range(EPOCHS):

    epoch_start = time.time()

    image_arch.train()

    train_losses = []

    for batch_num, (anchor, positive, negative) in enumerate(train_loader, 1):

        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        optimizer.zero_grad()

        A = image_arch(anchor)
        P = image_arch(positive)
        N = image_arch(negative)

        table, selected = mining.mine_negatives(
            A, P, N, mode, MARGIN
        )

        loss_value = model.loss(
            A, P, selected, MARGIN
        )

        loss_value.backward()
        optimizer.step()

        train_losses.append(loss_value.item())

        if batch_num % 20 == 0:
            print(
                f"Batch {batch_num}, "
                f"Loss: {loss_value.item():.4f}"
            )

    avg_train_loss = sum(train_losses) / len(train_losses)


    # ---------------- VALIDATION ----------------

    image_arch.eval()

    val_losses = []
    correct_triplets = 0
    total_triplets = 0

    with torch.no_grad():

        for anchor, positive, negative in val_loader:

            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)

            A = image_arch(anchor)
            P = image_arch(positive)
            N = image_arch(negative)

            # No mining during validation
            val_loss = model.loss(A, P, N, MARGIN)

            val_losses.append(val_loss.item())

            d_ap = F.pairwise_distance(A, P)
            d_an = F.pairwise_distance(A, N)

            correct_triplets += (d_ap < d_an).sum().item()
            total_triplets += len(anchor)

    avg_val_loss = sum(val_losses) / len(val_losses)

    accuracy = correct_triplets / total_triplets


    # ---------------- HISTORY ----------------

    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["triplet_accuracy"].append(accuracy)

    epoch_time = time.time() - epoch_start

    print(
        f"\nEpoch {epoch+1}/{EPOCHS} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Accuracy: {accuracy:.4f} | "
        f"Time: {epoch_time:.2f}s"
    )


print("\nTotal Training Time:",
      round(time.time() - start_time, 2), "seconds")


# ---------------- SAVE RESULTS ----------------

save_dir = os.path.join(data.project, "runs", mode + "_final")

os.makedirs(save_dir, exist_ok=True)

# Save history
with open(save_dir + "/history.json", "w") as f:
    json.dump(history, f, indent=4)

# Save model
torch.save(
    image_arch.state_dict(),
    save_dir + "/model.pth"
)

# Save configuration
config = {
    "mode": mode,
    "epochs": EPOCHS,
    "margin": MARGIN,
    "embedding_size": EMBEDDING_SIZE,
    "seed": SEED
}

with open(save_dir + "/config.json", "w") as f:
    json.dump(config, f, indent=4)

print("\nExperiment saved successfully!")
print("Location:", save_dir)
