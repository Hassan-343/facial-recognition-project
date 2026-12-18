
import torch
import torch.nn.functional as F


def mine_negatives(A, P, N, mode, margin):

    # Distance between every anchor and every negative
    table = torch.cdist(A, N)

    # Distance between each anchor and its own positive
    d_ap = F.pairwise_distance(A, P).unsqueeze(1)

    smallest_values=torch.argmin(table, dim=1)

    if mode=="hard":
        return table, N[smallest_values]
    return table, d_ap


if __name__ == "__main__":

    # Generate 32 random embeddings of size 128
    A = F.normalize(torch.randn(32, 128), dim=1)
    P = F.normalize(torch.randn(32, 128), dim=1)
    N = F.normalize(torch.randn(32, 128), dim=1)

    table, chosen = mine_negatives(A, P, N, "hard", 0.2)

    print("Distance table shape:", table.shape)
    print("Chosen negatives shape:", chosen.shape)
    print((F.pairwise_distance(A, chosen) <= F.pairwise_distance(A, N)).all())