# model_graphs.py
# Generates accuracy, confidence, precision/recall graphs

import face_recognition
import pickle
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict, Counter

# ── Paths ────────────────────────────────────────────────────
encodings_file = r"D:\dNi\scripts\encodings.pkl"
test_dataset   = r"D:\dNi\croppedFace"
output_folder  = r"D:\dNi\graphs"

TOLERANCE      = 0.38
MIN_CONFIDENCE = 63.0

os.makedirs(output_folder, exist_ok=True)

# ── Load encodings ───────────────────────────────────────────
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)

students = sorted([s for s in os.listdir(test_dataset)
                   if os.path.isdir(os.path.join(test_dataset, s))])

# ── Evaluate ─────────────────────────────────────────────────
print(f"Evaluating {len(students)} students...\n")

results = defaultdict(lambda: {
    "tp": 0, "fp": 0, "fn": 0, "confidences": [], "distances": []
})

all_distances  = []
all_labels     = []   # 1 = correct, 0 = wrong/unknown

for true_name in students:
    folder    = os.path.join(test_dataset, true_name)
    img_files = [f for f in os.listdir(folder)
                 if f.lower().endswith(('.jpg', '.png'))]

    for img_file in img_files:
        try:
            image     = face_recognition.load_image_file(
                            os.path.join(folder, img_file))
            encodings = face_recognition.face_encodings(image)
            if len(encodings) != 1:
                continue

            distances  = face_recognition.face_distance(
                             data["encodings"], encodings[0])
            best_idx   = np.argmin(distances)
            best_dist  = distances[best_idx]
            confidence = round((1 - best_dist) * 100, 1)
            pred_name  = data["names"][best_idx]

            all_distances.append(best_dist)

            if best_dist < TOLERANCE and confidence >= MIN_CONFIDENCE:
                if pred_name == true_name:
                    results[true_name]["tp"] += 1
                    results[true_name]["confidences"].append(confidence)
                    all_labels.append(1)
                else:
                    results[true_name]["fn"] += 1
                    results[pred_name]["fp"] += 1
                    all_labels.append(0)
            else:
                results[true_name]["fn"] += 1
                all_labels.append(0)

            results[true_name]["distances"].append(best_dist)

        except Exception:
            continue

# ── Compute per-student metrics ───────────────────────────────
names      = []
precisions = []
recalls    = []
f1s        = []
avg_confs  = []
enc_counts = []

enc_counter = Counter(data["names"])

for name in students:
    tp = results[name]["tp"]
    fp = results[name]["fp"]
    fn = results[name]["fn"]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)
    avg_conf  = np.mean(results[name]["confidences"]) if results[name]["confidences"] else 0

    names.append(name)
    precisions.append(precision * 100)
    recalls.append(recall * 100)
    f1s.append(f1 * 100)
    avg_confs.append(avg_conf)
    enc_counts.append(enc_counter[name])

# ════════════════════════════════════════════════════════════
# GRAPH 1 — Per-student F1 Score
# ════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(18, 6))
colors  = ['#2ecc71' if f == 100 else '#e74c3c' for f in f1s]
bars    = ax.bar(names, f1s, color=colors, edgecolor='white', linewidth=0.5)
ax.set_title('F1 Score per Student', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('F1 Score (%)')
ax.set_ylim(0, 110)
ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
for bar, val in zip(bars, f1s):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val:.0f}%', ha='center', va='bottom', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'graph1_f1_scores.png'), dpi=150)
plt.close()
print("✅ Graph 1 saved — F1 scores")

# ════════════════════════════════════════════════════════════
# GRAPH 2 — Average Confidence per Student
# ════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(18, 6))
colors  = ['#3498db' if c >= 95 else '#e67e22' if c >= 80 else '#e74c3c'
           for c in avg_confs]
bars    = ax.bar(names, avg_confs, color=colors, edgecolor='white', linewidth=0.5)
ax.set_title('Average Confidence per Student', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Confidence (%)')
ax.set_ylim(0, 110)
ax.axhline(y=95, color='green',  linestyle='--', alpha=0.5, label='95% threshold')
ax.axhline(y=80, color='orange', linestyle='--', alpha=0.5, label='80% threshold')
ax.legend()
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
for bar, val in zip(bars, avg_confs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'graph2_confidence.png'), dpi=150)
plt.close()
print("✅ Graph 2 saved — Confidence per student")

# ════════════════════════════════════════════════════════════
# GRAPH 3 — Precision vs Recall per Student
# ════════════════════════════════════════════════════════════
x      = np.arange(len(names))
width  = 0.35
fig, ax = plt.subplots(figsize=(18, 6))
ax.bar(x - width/2, precisions, width, label='Precision',
       color='#3498db', edgecolor='white')
ax.bar(x + width/2, recalls,    width, label='Recall',
       color='#e74c3c', edgecolor='white')
ax.set_title('Precision vs Recall per Student', fontsize=16,
             fontweight='bold', pad=15)
ax.set_ylabel('Score (%)')
ax.set_ylim(0, 115)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'graph3_precision_recall.png'), dpi=150)
plt.close()
print("✅ Graph 3 saved — Precision vs Recall")

# ════════════════════════════════════════════════════════════
# GRAPH 4 — Encoding Count per Student
# ════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(18, 6))
colors  = ['#2ecc71' if c >= 300 else '#e67e22' if c >= 250 else '#e74c3c'
           for c in enc_counts]
bars    = ax.bar(names, enc_counts, color=colors, edgecolor='white', linewidth=0.5)
ax.set_title('Encoding Count per Student', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Number of Encodings')
ax.axhline(y=250, color='orange', linestyle='--', alpha=0.7, label='Min recommended (250)')
ax.axhline(y=300, color='green',  linestyle='--', alpha=0.7, label='Good threshold (300)')
ax.legend()
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
for bar, val in zip(bars, enc_counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
            str(val), ha='center', va='bottom', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'graph4_encoding_counts.png'), dpi=150)
plt.close()
print("✅ Graph 4 saved — Encoding counts")

# ════════════════════════════════════════════════════════════
# GRAPH 5 — Distance Distribution (correct vs threshold)
# ════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 5))
correct_dists = [d for d, l in zip(all_distances, all_labels) if l == 1]
wrong_dists   = [d for d, l in zip(all_distances, all_labels) if l == 0]
ax.hist(correct_dists, bins=50, alpha=0.7, color='#2ecc71', label='Correct matches')
ax.hist(wrong_dists,   bins=50, alpha=0.7, color='#e74c3c', label='Wrong/Unknown')
ax.axvline(x=TOLERANCE, color='black', linestyle='--',
           linewidth=2, label=f'Tolerance ({TOLERANCE})')
ax.set_title('Face Distance Distribution', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Euclidean Distance')
ax.set_ylabel('Count')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'graph5_distance_distribution.png'), dpi=150)
plt.close()
print("✅ Graph 5 saved — Distance distribution")

# ════════════════════════════════════════════════════════════
# GRAPH 6 — Overall Summary Pie Chart
# ════════════════════════════════════════════════════════════
correct  = sum(1 for l in all_labels if l == 1)
wrong    = sum(1 for l in all_labels if l == 0)
total    = len(all_labels)

fig, ax = plt.subplots(figsize=(7, 7))
sizes   = [correct, wrong]
labels  = [f'Correct\n{correct} ({100*correct/total:.1f}%)',
           f'Wrong/Unknown\n{wrong} ({100*wrong/total:.1f}%)']
colors  = ['#2ecc71', '#e74c3c']
explode = (0.05, 0.05)
ax.pie(sizes, labels=labels, colors=colors, explode=explode,
       autopct='%1.1f%%', startangle=90,
       textprops={'fontsize': 12})
ax.set_title('Overall Recognition Results', fontsize=16,
             fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'graph6_overall_pie.png'), dpi=150)
plt.close()
print("✅ Graph 6 saved — Overall pie chart")

# ── Final summary ─────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"  Total tested     : {total}")
print(f"  Correct          : {correct} ({100*correct/total:.1f}%)")
print(f"  Macro F1         : {np.mean(f1s):.1f}%")
print(f"  Avg Confidence   : {np.mean(avg_confs):.1f}%")
print(f"{'='*50}")
print(f"\nAll graphs saved to: {output_folder}")