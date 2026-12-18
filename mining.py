
import torch
import torch.nn.functional as F


def mine_negatives(A, P, N, mode, margin):

    table = torch.cdist(A, N)
    d_ap = F.pairwise_distance(A, P).unsqueeze(1)

    if mode == "hard":

        idx = torch.argmin(table, dim=1)
        return table, N[idx]

    elif mode == "semihard":

        mask = (table > d_ap) & (table < d_ap + margin)

        candidates = torch.where(
            mask, table, torch.full_like(table, float("inf"))
        )

        idx = torch.argmin(candidates, dim=1)

        has_candidate = mask.any(dim=1)

        selected = N[idx]

        selected = torch.where(
            has_candidate.unsqueeze(1), selected, N
        )

        return table, selected

    elif mode == "easy":

        mask = table > d_ap + margin

        candidates = torch.where(
            mask, table, torch.full_like(table, float("-inf"))
        )

        idx = torch.argmax(candidates, dim=1)

        has_candidate = mask.any(dim=1)

        selected = N[idx]

        selected = torch.where(
            has_candidate.unsqueeze(1), selected, N
        )

        return table, selected

    else:
        raise ValueError("Unknown mining mode")

if __name__ == "__main__":

    # Generate 32 random embeddings of size 128
    A = F.normalize(torch.randn(32, 128), dim=1)
    P = F.normalize(torch.randn(32, 128), dim=1)
    N = F.normalize(torch.randn(32, 128), dim=1)
    
    for x in ['hard','semihard','easy']:
        	
        table, chosen = mine_negatives(A, P, N, x , 0.2) 
        
        print("Distance table shape:", table.shape)
        print("Chosen negatives shape:", chosen.shape)
    