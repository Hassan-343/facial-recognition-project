
import numpy as np
import torch
import random
from torch.utils.data import Dataset

class my_dataset(Dataset):

    def __init__(self, images, labels, list_ids):
        self.images = images
        self.labels = labels
        self.dic = {}

        # Store image indices for each person
        for pid in list_ids:
            self.dic[pid] = np.where(labels == pid)[0]

        # People having at least 2 images
        self.eligible_ids = [
            pid for pid in self.dic if len(self.dic[pid]) >= 2
        ]

        self.all_ids = list(self.dic.keys())

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        # Select anchor person
        anchor_id = random.choice(self.eligible_ids)

        # Select two different images of that person
        anchor_idx, positive_idx = np.random.choice(
            self.dic[anchor_id], 2, replace=False
        )

        # Select a different person
        negative_id = random.choice([
            pid for pid in self.all_ids if pid != anchor_id
        ])

        negative_idx = random.choice(self.dic[negative_id])

        # Get images
        anchor = self.images[anchor_idx]
        positive = self.images[positive_idx]
        negative = self.images[negative_idx]

        # Convert HWC to CHW and scale
        def convert(img):
            img = img.transpose(2, 0, 1)
            return torch.tensor(img, dtype=torch.float32)

        return convert(anchor), convert(positive), convert(negative)
