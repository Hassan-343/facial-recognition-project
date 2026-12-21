
import os
import json
import matplotlib.pyplot as plt

# Project directory
project = r"C:/Users/Warai/facial-recognition-project"

modes = ["easy", "semihard", "hard"]

# Store results for all modes
results = {}

for mode in modes:
    history_path = os.path.join(project, "runs", mode, "history.json")

    with open(history_path, "r") as f:
        results[mode] = json.load(f)


# Common plotting function
def plot_metric(metric, title, ylabel, filename):

    plt.figure(figsize=(9, 5))

    for mode in modes:
        values = results[mode][metric]

        # Epoch numbers start from 1
        epochs = range(1, len(values) + 1)

        plt.plot(epochs, values, marker="o", label=mode)

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)

    # Save before showing
    save_path = os.path.join(project, filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    print(f"Saved: {save_path}")

    plt.show()
    plt.close()


# Plot 1: Training loss
plot_metric(
    "train_loss",
    "Training Loss Comparison",
    "Training Loss",
    "training_loss_comparison.png"
)

# Plot 2: Validation loss
plot_metric(
    "val_loss",
    "Validation Loss Comparison",
    "Validation Loss",
    "validation_loss_comparison.png"
)

# Plot 3: Validation triplet accuracy
plot_metric(
    "triplet_accuracy",
    "Validation Triplet Accuracy Comparison",
    "Triplet Accuracy",
    "validation_accuracy_comparison.png"
)


# Print final comparison table
print("\nFINAL EPOCH COMPARISON")
print("-" * 55)
print(f"{'Mode':<15}{'Validation Loss':<20}{'Accuracy':<15}")
print("-" * 55)

for mode in modes:

    final_val_loss = results[mode]["val_loss"][-1]
    final_accuracy = results[mode]["triplet_accuracy"][-1]

    print(
        f"{mode:<15}"
        f"{final_val_loss:<20.6f}"
        f"{final_accuracy:<15.4f}"
    )

print("-" * 55)
