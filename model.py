
import torch
import torch.nn as nn
import torch.nn.functional as F

class architecture(nn.Module):

    def __init__(self, embedding_size=128):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(256, embedding_size)

    def forward(self, x):

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)

        x = F.normalize(x, p=2, dim=1)

        return x

def loss(A, P, N, margin=0.2):

    positive_distance = F.pairwise_distance(A, P, p=2)
    negative_distance = F.pairwise_distance(A, N, p=2)

    triplet_loss = torch.clamp(
        positive_distance - negative_distance + margin,
        min=0
    )

    return triplet_loss.mean()


if __name__ == "__main__":

    # 1. Build model and test random input
    model = architecture(embedding_size=128)

    x = torch.randn(32, 3, 125, 94)

    output = model(x)

    # 2. Print output shape and embedding norms
    print("Output shape:", output.shape)
    print("First 5 embedding norms:", output.norm(dim=1)[:5])

    # 3. Test triplet loss with random normalized embeddings
    A = F.normalize(torch.randn(32, 128), dim=1)
    P = F.normalize(torch.randn(32, 128), dim=1)
    N = F.normalize(torch.randn(32, 128), dim=1)

    loss_value = loss(A, P, N, margin=0.2)

    print("Triplet Loss:", loss_value.item())
