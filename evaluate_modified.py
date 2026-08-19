# recognize_group.py — Full script with confidence tracking,
# encoding count check and tuned tolerance for 47 students

import face_recognition
import cv2
import pickle
import numpy as np
import os
from collections import Counter

# ── Paths ────────────────────────────────────────────────────
encodings_file = r"D:\dNi\scripts\encodings.pkl"
group_photo    = r"D:\dNi\test1.jpg"
output_photo   = r"D:\dNi\result_group2.jpg"

# ── Tuning ───────────────────────────────────────────────────
TOLERANCE      = 0.38
MIN_CONFIDENCE = 63.0

# ── Load encodings ───────────────────────────────────────────
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)

all_students = sorted(set(data["names"]))
print(f"Loaded {len(data['encodings'])} encodings for {len(all_students)} students\n")

# ── Encoding count check per student ─────────────────────────
print("Encoding count per student:")
counts = Counter(data["names"])
weak_students = []
for name, count in sorted(counts.items(), key=lambda x: x[1]):
    flag = "⚠️ " if count < 250 else "✅"
    if count < 250:
        weak_students.append(name)
    print(f"  {flag} {name:<25} → {count} encodings")

if weak_students:
    print(f"\n⚠️  Students needing more photos: {', '.join(weak_students)}")
print()

# ── Load image ───────────────────────────────────────────────
print("Loading group photo...")
image     = face_recognition.load_image_file(group_photo)
image_bgr = cv2.imread(group_photo)
h, w      = image.shape[:2]
print(f"Image size: {w}x{h}\n")

# ── Multi-scale detection ─────────────────────────────────────
print("Detecting faces at multiple scales...")
all_locations = []

for scale in [1.0, 1.5, 2.0]:
    scaled = cv2.resize(image, (int(w * scale), int(h * scale)))
    locs   = face_recognition.face_locations(scaled, model="hog",
                                              number_of_times_to_upsample=2)
    for (top, right, bottom, left) in locs:
        all_locations.append((int(top / scale), int(right / scale),
                               int(bottom / scale), int(left / scale)))

# ── Deduplicate ───────────────────────────────────────────────
def boxes_overlap(b1, b2, threshold=0.35):
    t1, r1, b1_, l1 = b1
    t2, r2, b2_, l2 = b2
    it = max(t1, t2); il = max(l1, l2)
    ib = min(b1_, b2_); ir = min(r1, r2)
    if ib < it or ir < il:
        return False
    ia = (ib - it) * (ir - il)
    ua = (b1_ - t1) * (r1 - l1) + (b2_ - t2) * (r2 - l2) - ia
    return (ia / ua) > threshold if ua > 0 else False

unique_locations = []
for loc in all_locations:
    if not any(boxes_overlap(loc, k) for k in unique_locations):
        unique_locations.append(loc)

print(f"Raw detections : {len(all_locations)}")
print(f"Unique faces   : {len(unique_locations)}\n")

# ── Recognize ─────────────────────────────────────────────────
face_encodings = face_recognition.face_encodings(image, unique_locations)

recognized     = []
name_confidence = {}   # name → highest confidence
unknown        = 0

for face_encoding, face_loc in zip(face_encodings, unique_locations):
    distances  = face_recognition.face_distance(data["encodings"], face_encoding)
    best_idx   = np.argmin(distances)
    best_dist  = distances[best_idx]
    confidence = round((1 - best_dist) * 100, 1)

    top, right, bottom, left = face_loc

    if best_dist < TOLERANCE and confidence >= MIN_CONFIDENCE:
        name  = data["names"][best_idx]
        label = f"{name} ({confidence}%)"
        color = (0, 200, 0)   # green
        recognized.append(name)

        # Keep highest confidence per person
        if name not in name_confidence or confidence > name_confidence[name]:
            name_confidence[name] = confidence
    else:
        label = f"Unknown ({confidence}%)"
        color = (0, 0, 255)   # red
        unknown += 1

    cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
    cv2.rectangle(image_bgr, (left, bottom), (right, bottom + 25), color, cv2.FILLED)
    cv2.putText(image_bgr, label, (left + 2, bottom + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

cv2.imwrite(output_photo, image_bgr)

# ── Summary ───────────────────────────────────────────────────
recognized_unique = list(set(recognized))
absent            = [s for s in all_students if s not in recognized_unique]

print("=" * 50)
print(f"  Total faces detected : {len(unique_locations)}")
print(f"  Recognized           : {len(recognized_unique)}")
print(f"  Unknown faces        : {unknown}")
print(f"  Absent / Missed      : {len(absent)}")
print("=" * 50)

print("\n✅ Recognized (with confidence):")
for name, conf in sorted(name_confidence.items()):
    flag = "⚠️ " if conf < 65 else "✅"
    print(f"   {flag} {name:<25} → {conf}%")

print("\n❌ Absent:")
for name in sorted(absent):
    print(f"   → {name}")

print(f"\nResult saved to: {output_photo}")