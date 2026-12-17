import numpy as np
import matplotlib.pyplot as plt
project = "C:/Users/Warai/facial-recognition-project"

from sklearn.datasets import fetch_lfw_people

# 1. Load LFW dataset
lfw = fetch_lfw_people(
    data_home="C:/Users/Warai/facial-recognition-project/data",
    color=True,
    resize=1.0
)

X = lfw.images
y = lfw.target

# 2. Print dataset information
print("Number of images:", X.shape[0])
print("Number of people:", len(lfw.target_names))
print("Image shape:", X.shape[1:])

# 3. Count images per person
person_ids, image_counts = np.unique(y, return_counts=True)

print("\nPerson IDs:", person_ids)
print("Image counts:", image_counts)

# 4. Count people with only one image
single_image_people = np.sum(image_counts == 1)

print("\nPeople with only 1 image:", single_image_people)

# 5. Histogram of images per person
plt.figure(figsize=(10, 5))
plt.hist(image_counts, bins=20)

plt.xlabel("Number of images per person")
plt.ylabel("Number of people")
plt.title("Distribution of Images per Person")

plt.tight_layout()
plt.savefig(project + "/lfw_histogram.png", dpi=300, bbox_inches="tight")
plt.show()

# 6. Bar chart of top 10 people
idx = np.argsort(image_counts)[::-1][:10]

plt.figure(figsize=(12, 6))
plt.bar(range(10), image_counts[idx])

plt.xticks(range(10), person_ids[idx])
plt.xlabel("Person ID")
plt.ylabel("Number of images")
plt.title("Top 10 People by Image Count")

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()

plt.savefig(project + "/lfw_top10.png", dpi=300, bbox_inches="tight")
plt.show()

