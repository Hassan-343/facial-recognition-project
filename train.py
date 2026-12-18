
import sys
sys.path.append("C:/Users/Warai/facial-recognition-project")

import torch
import time
import json
import torch.optim as optim
from torch.utils.data import DataLoader

import random
import numpy as np


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

from dataset import my_dataset
import data
import model

# Load data
X, y, target = data.load_data()

# Load person IDs
with open(data.project + "/split.json", "r") as f:
    split_data = json.load(f)

train_ids = split_data["train_ids"]
val_ids = split_data["val_ids"]

# Create datasets
set_seed(42)
train_dataset = my_dataset(X, y, train_ids)
val_dataset = my_dataset(X, y, val_ids)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Model and optimizer
image_arch = model.architecture(embedding_size=128).to(device)
optimizer = optim.Adam(image_arch.parameters(), lr=0.001)

loss_list = []

# Start epoch timer
start_time = time.time()

# Training
image_arch.train()

for batch_num, (anchor, positive, negative) in enumerate(train_loader, 1):

    anchor = anchor.to(device)
    positive = positive.to(device)
    negative = negative.to(device)

    optimizer.zero_grad()

    A = image_arch(anchor)
    P = image_arch(positive)
    N = image_arch(negative)

    loss_value = model.loss(A, P, N, margin=0.2)

    loss_value.backward()
    optimizer.step()

    loss_list.append(loss_value.item())

    if batch_num % 20 == 0:
        print(f"Batch {batch_num}, Loss: {loss_value.item():.4f}")

print("\nTraining Loss:", sum(loss_list) / len(loss_list))

# Epoch time
epoch_time = time.time() - start_time
print(f"Epoch Time: {epoch_time:.2f} seconds")


# Validation
set_seed(42)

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

        val_loss = model.loss(A, P, N, margin=0.2)
        val_losses.append(val_loss.item())

        # Calculate distances
        d_ap = torch.nn.functional.pairwise_distance(A, P)
        d_an = torch.nn.functional.pairwise_distance(A, N)

        correct_triplets += (d_ap < d_an).sum().item()
        total_triplets += len(anchor)

print("\nValidation Loss:", sum(val_losses) / len(val_losses))
print("Triplet Accuracy:", correct_triplets / total_triplets)
