"""Part C: verification + identification on unseen people. Run: python test.py"""
import json, random
import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve
from data import load_data, load_splits
from common import ROOT, RUN, load_model, embed, match

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
random.seed(42)

def load_people(idx):
    seen, keep = {}, []
    for i in idx:                      # at most 20 images per person
        seen[y_all[i]] = seen.get(y_all[i], 0) + 1
        if seen[y_all[i]] <= 20:
            keep.append(i)
    # RGB 0..1 -> BGR 0..255, the format embed() expects
    images = [(X[i][..., ::-1] * 255).round().astype(np.uint8) for i in keep]
    return images, y_all[keep], embed(net, images)

def make_pairs(labels, emb, n=3000):
    by = {}
    for i, l in enumerate(labels):
        by.setdefault(l, []).append(i)
    multi = [v for v in by.values() if len(v) > 1]
    pairs = [(*random.sample(random.choice(multi), 2), 1) for _ in range(n)]
    while len(pairs) < 2 * n:
        a, b = random.sample(range(len(labels)), 2)
        if labels[a] != labels[b]:
            pairs.append((a, b, 0))
    d = np.array([np.linalg.norm(emb[a] - emb[b]) for a, b, _ in pairs])
    return pairs, d, np.array([p[2] for p in pairs])

def open_set(labels, emb):
    by = {}
    for i, l in enumerate(labels):
        by.setdefault(l, []).append(i)
    gallery, known, unknown = {}, [], []
    for name, idx in by.items():
        if len(idx) >= 4:
            gallery[name] = emb[idx[:3]]
            known += idx[3:]
        else:
            unknown += idx
    return gallery, known, unknown

def score_id(labels, emb, method, t):
    gallery, known, unknown = open_set(labels, emb)
    k = np.mean([match(emb[i], gallery, method, t)[0] == labels[i] for i in known])
    u = np.mean([match(emb[i], gallery, method, t)[0] == "Unknown" for i in unknown])
    return float(k), float(u)

net = load_model()
X, y_all, person_names = load_data()
_, val_idx, test_idx = load_splits(y_all)
_, val_y, val_e = load_people(val_idx)
test_x, test_y, test_e = load_people(test_idx)

# Thresholds are chosen on VALIDATION people and reported on TEST people
_, vd, vy = make_pairs(val_y, val_e)
grid = np.linspace(0.3, 1.6, 66)
thr = float(max(grid, key=lambda t: np.mean((vd <= t) == vy)))
pairs, d, y = make_pairs(test_y, test_e)
pred = d <= thr
acc, auc = float(np.mean(pred == y)), float(roc_auc_score(y, -d))

best = {}
for method in ("nearest", "centroid"):
    t = max(grid[::3], key=lambda t: sum(score_id(val_y, val_e, method, t)))
    best[method] = (float(t), sum(score_id(val_y, val_e, method, t)) / 2)
method = max(best, key=lambda m: best[m][1])
id_report = {}
for m, (t, _) in best.items():
    k, u = score_id(test_y, test_e, m, t)
    id_report[m] = {"threshold": t, "known_correct": k, "unknown_rejected": u}

report = {"verification_accuracy": acc, "auc": auc, "threshold": thr,
          "identification": id_report, "chosen_method": method}
print(json.dumps(report, indent=2))
(OUT / "metrics.json").write_text(json.dumps(report, indent=2))
(RUN / "inference.json").write_text(json.dumps(
    {"method": method, "threshold": best[method][0], "verify_threshold": thr}))

fpr, tpr, _ = roc_curve(y, -d)
plt.figure(); plt.plot(fpr, tpr, label=f"AUC={auc:.3f}"); plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend()
plt.savefig(OUT / "roc.png"); plt.close()

plt.figure()
for val, name in ((1, "same"), (0, "different")):
    plt.hist(d[y == val], bins=50, alpha=0.6, label=name)
plt.axvline(thr, color="k", label="threshold"); plt.xlabel("Distance"); plt.legend()
plt.savefig(OUT / "distances.png"); plt.close()

names, counts = np.unique(test_y, return_counts=True)
top = names[np.argsort(-counts)[:10]]
keep = np.isin(test_y, top)
xy = TSNE(n_components=2, perplexity=min(30, keep.sum() - 1), random_state=42).fit_transform(test_e[keep])
plt.figure(figsize=(9, 7))
for n in top:
    m = test_y[keep] == n
    plt.scatter(*xy[m].T, label=person_names[n], s=15)
plt.legend(fontsize=7); plt.savefig(OUT / "tsne.png"); plt.close()

fig, ax = plt.subplots(4, 2, figsize=(5, 10))
rows = [("Correct same", (pred == y) & (y == 1)), ("Correct different", (pred == y) & (y == 0)),
        ("Missed match", (pred != y) & (y == 1)), ("False match", (pred != y) & (y == 0))]
for row, (title, mask) in zip(ax, rows):
    for a in row: a.axis("off")
    if mask.any():
        i = int(np.flatnonzero(mask)[0])
        for a, j in zip(row, pairs[i][:2]):
            a.imshow(cv2.cvtColor(test_x[j], cv2.COLOR_BGR2RGB))
            a.set_title(f"{title} d={d[i]:.2f}", fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "examples.png")
print("Plots saved in", OUT)
