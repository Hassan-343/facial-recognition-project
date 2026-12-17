
import json
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import ShuffleSplit

# 1. Load LFW
project = "C:/Users/Warai/facial-recognition-project"

lfw = fetch_lfw_people(data_home=project + "/data", color=True)
y = lfw.target

# 2. Get unique person IDs
person_ids = np.unique(y)

# 3. Split IDs into 70%, 15%, 15%
split = ShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
train_idx, temp_idx = next(split.split(person_ids))

train_ids = person_ids[train_idx]
temp_ids = person_ids[temp_idx]

split = ShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
val_idx, test_idx = next(split.split(temp_ids))

val_ids = temp_ids[val_idx]
test_ids = temp_ids[test_idx]

# 4. Check for overlapping IDs
print("Train & Validation:", set(train_ids) & set(val_ids))
print("Train & Test:", set(train_ids) & set(test_ids))
print("Validation & Test:", set(val_ids) & set(test_ids))

# 5. Print statistics
def stats(name, ids):
    counts = np.array([np.sum(y == pid) for pid in ids])

    print(f"\n{name}")
    print("People:", len(ids))
    print("Images:", counts.sum())
    print("People with 2+ images:", np.sum(counts >= 2))

stats("Training", train_ids)
stats("Validation", val_ids)
stats("Testing", test_ids)

# 6. Save splits
with open(project + "/split.json", "w") as f:
    json.dump({
        "train_ids": train_ids.tolist(),
        "val_ids": val_ids.tolist(),
        "test_ids": test_ids.tolist()
    }, f, indent=4)
