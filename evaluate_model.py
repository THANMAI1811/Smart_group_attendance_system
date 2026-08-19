# Model Evaluation: Accuracy, Precision, Recall, F1, Confidence
# Tests the model against your dataset_cropped (original unaugmented images)

import face_recognition
import pickle
import numpy as np
import os
from collections import defaultdict

# Paths
encodings_file = r"D:\dNi\scripts\encodings.pkl"
test_dataset   = r"D:\dNi\croppedFace"   # tests on original clean crops

TOLERANCE      = 0.38
MIN_CONFIDENCE = 63.0

# Load encodings
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)
print(f"Loaded {len(data['encodings'])} encodings for {len(set(data['names']))} students\n")

# ── Per-student metrics ──────────────────────────────────────
results = defaultdict(lambda: {
    "tp": 0,  # correctly identified as themselves
    "fp": 0,  # wrongly identified as someone else
    "fn": 0,  # present but missed / marked unknown
    "confidences": []
})

students = [s for s in os.listdir(test_dataset)
            if os.path.isdir(os.path.join(test_dataset, s))]

total_tested  = 0
total_correct = 0
total_unknown = 0
total_wrong   = 0

print(f"Testing on {len(students)} students from dataset_cropped...\n")

for true_name in students:
    folder    = os.path.join(test_dataset, true_name)
    img_files = [f for f in os.listdir(folder)
                 if f.lower().endswith(('.jpg', '.png'))]

    for img_file in img_files:
        img_path = os.path.join(folder, img_file)

        try:
            image     = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)

            if len(encodings) != 1:
                continue

            face_enc   = encodings[0]
            distances  = face_recognition.face_distance(data["encodings"], face_enc)
            best_idx   = np.argmin(distances)
            best_dist  = distances[best_idx]
            confidence = round((1 - best_dist) * 100, 1)
            pred_name  = data["names"][best_idx]

            total_tested += 1

            if best_dist < TOLERANCE and confidence >= MIN_CONFIDENCE:
                if pred_name == true_name:
                    # Correct identification
                    results[true_name]["tp"] += 1
                    results[true_name]["confidences"].append(confidence)
                    total_correct += 1
                else:
                    # Wrong person identified
                    results[true_name]["fn"] += 1
                    results[pred_name]["fp"] += 1
                    total_wrong += 1
            else:
                # Marked as unknown
                results[true_name]["fn"] += 1
                total_unknown += 1

        except Exception:
            continue

# ── Per-student report ───────────────────────────────────────
print("=" * 70)
print(f"{'Student':<25} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Avg Conf':>10} {'Status':>8}")
print("=" * 70)

all_precisions = []
all_recalls    = []
all_f1s        = []
all_confs      = []

for name in sorted(students):
    tp = results[name]["tp"]
    fp = results[name]["fp"]
    fn = results[name]["fn"]
    confidences = results[name]["confidences"]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    avg_conf  = round(np.mean(confidences), 1) if confidences else 0.0

    all_precisions.append(precision)
    all_recalls.append(recall)
    all_f1s.append(f1)
    if avg_conf > 0:
        all_confs.append(avg_conf)

    # Flag weak students
    flag = "⚠️ " if f1 < 0.75 or avg_conf < 63 else "✅"

    print(f"{name:<25} {precision:>9.1%} {recall:>7.1%} {f1:>7.1%} "
          f"{avg_conf:>9.1f}% {flag:>6}")

# ── Overall metrics ──────────────────────────────────────────
print("=" * 70)
print(f"\n{'OVERALL RESULTS':}")
print(f"  Total images tested  : {total_tested}")
print(f"  Correctly identified : {total_correct}  ({100*total_correct/total_tested:.1f}%)")
print(f"  Wrong identification : {total_wrong}   ({100*total_wrong/total_tested:.1f}%)")
print(f"  Marked as unknown    : {total_unknown}  ({100*total_unknown/total_tested:.1f}%)")
print(f"\n  Macro Precision      : {np.mean(all_precisions):.1%}")
print(f"  Macro Recall         : {np.mean(all_recalls):.1%}")
print(f"  Macro F1 Score       : {np.mean(all_f1s):.1%}")
print(f"  Average Confidence   : {np.mean(all_confs):.1f}%")
print("=" * 70)

# ── Weak students list ───────────────────────────────────────
weak = [(n, round(np.mean(results[n]["confidences"]),1))
        for n in students
        if results[n]["confidences"] and
        np.mean(results[n]["confidences"]) < 65]

if weak:
    print(f"\n⚠️  Students needing better photos (avg conf < 65%):")
    for name, conf in sorted(weak, key=lambda x: x[1]):
        print(f"   → {name:<25} avg confidence: {conf}%")
else:
    print("\n✅ All students have good confidence scores!")