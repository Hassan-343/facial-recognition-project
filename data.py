
import json
import numpy as np
from sklearn.datasets import fetch_lfw_people

project = "C:/Users/Warai/facial-recognition-project"


# 1. Load LFW dataset
def load_data():

    lfw = fetch_lfw_people(
        data_home=project + "/data",
        color=True
    )

    X = lfw.images
    y = lfw.target
    names = lfw.target_names

    return X, y, names


# 2. Load saved splits and get image indices
def load_splits(y):

    with open(project + "/split.json", "r") as f:
        split_data = json.load(f)

    train = split_data["train_ids"]
    val = split_data["val_ids"]
    test = split_data["test_ids"]

    train_idx = np.where(np.isin(y, train))[0]
    val_idx = np.where(np.isin(y, val))[0]
    test_idx = np.where(np.isin(y, test))[0]

    return train_idx, val_idx, test_idx
