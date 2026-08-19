# recognize_retina.py
# RetinaFace detection + dlib recognition
# Best for small, distant, angled faces

from retinaface import RetinaFace
import face_recognition
import cv2
import pickle
import numpy as np
import csv
from datetime import datetime

# ── Paths ─────────────────────────────────────────────────────
encodings_file = r"D:\dNi\scripts\encodings.pkl"
group_photo    = r"D:\dNi\test1.jpg"# update
output_photo   = r"D:\dNi\result_retina.jpg"
csv_output     = r"D:\dNi\attendance_retina.csv"

TOLERANCE      = 0.48
MIN_CONFIDENCE = 54.0

# ── Load encodings ────────────────────────────────────────────
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)

all_students = sorted(set(data["names"]))
print(f"Loaded {len(data['encodings'])} encodings for {len(all_students)} students\n")

# ── Load image ────────────────────────────────────────────────
print("Loading group photo...")
image_bgr = cv2.imread(group_photo)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
h, w      = image_bgr.shape[:2]
print(f"Image size: {w}x{h}\n")

# ── Detect faces with RetinaFace ──────────────────────────────
print("Detecting faces with RetinaFace (may take 30–60 seconds)...")
detections = RetinaFace.detect_faces(group_photo)

if not isinstance(detections, dict):
    print("No faces detected!")
    exit()

print(f"RetinaFace detected {len(detections)} faces\n")

# ── Extract face locations ────────────────────────────────────
face_locations = []
face_scores    = []

for key, face_data in detections.items():
    box   = face_data["facial_area"]   # [x1, y1, x2, y2]
    score = face_data["score"]

    x1, y1, x2, y2 = box
    top    = max(0, y1)
    right  = min(w, x2)
    bottom = min(h, y2)
    left   = max(0, x1)

    face_locations.append((top, right, bottom, left))
    face_scores.append(score)
    print(f"  {key}: score={score:.2f} size={x2-x1}x{y2-y1}px")

print(f"\nProcessing {len(face_locations)} faces...\n")

# ── Encode and recognize ──────────────────────────────────────
name_confidence = {}
unknown         = 0

for idx, (loc, score) in enumerate(zip(face_locations, face_scores)):
    top, right, bottom, left = loc
    face_h = bottom - top
    face_w = right  - left

    # Crop with padding
    pad = 20
    y1c = max(0, top  - pad);  y2c = min(h, bottom + pad)
    x1c = max(0, left - pad);  x2c = min(w, right  + pad)
    face_crop = image_rgb[y1c:y2c, x1c:x2c]

    # Upscale small faces before encoding
    if face_h < 80 or face_w < 80:
        scale    = max(128 / face_h, 128 / face_w)
        new_h    = int(face_crop.shape[0] * scale)
        new_w    = int(face_crop.shape[1] * scale)
        face_crop = cv2.resize(face_crop, (new_w, new_h),
                               interpolation=cv2.INTER_LANCZOS4)
        print(f"  Face {idx+1}: {face_h}px → upscaled {scale:.1f}x to {new_h}px")

    # Encode
    encodings = face_recognition.face_encodings(face_crop)

    # Retry with larger size if failed
    if len(encodings) == 0:
        face_crop2 = cv2.resize(face_crop, (256, 256),
                                interpolation=cv2.INTER_LANCZOS4)
        encodings  = face_recognition.face_encodings(face_crop2)

    if len(encodings) == 0:
        label = "No encoding"
        color = (128, 128, 128)  # gray
        unknown += 1
        cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
        cv2.rectangle(image_bgr, (left, bottom), (right, bottom+25), color, cv2.FILLED)
        cv2.putText(image_bgr, label, (left+2, bottom+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
        continue

    # Match against known encodings
    enc        = encodings[0]
    distances  = face_recognition.face_distance(data["encodings"], enc)
    best_idx   = np.argmin(distances)
    best_dist  = distances[best_idx]
    confidence = round((1 - best_dist) * 100, 1)

    if best_dist < TOLERANCE and confidence >= MIN_CONFIDENCE:
        name  = data["names"][best_idx]
        color = (0, 200, 0)   # green
        if name not in name_confidence or confidence > name_confidence[name]:
            name_confidence[name] = confidence
    else:
        name  = "Unknown"
        color = (0, 0, 255)   # red
        unknown += 1

    label = f"{name} ({confidence}%)"
    cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
    cv2.rectangle(image_bgr, (left, bottom), (right, bottom+25), color, cv2.FILLED)
    cv2.putText(image_bgr, label, (left+2, bottom+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

cv2.imwrite(output_photo, image_bgr)

# ── Save CSV ──────────────────────────────────────────────────
date_str = datetime.now().strftime("%Y-%m-%d")
time_str = datetime.now().strftime("%H:%M:%S")

with open(csv_output, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "Status", "Confidence", "Date", "Time"])
    for name in all_students:
        if name in name_confidence:
            writer.writerow([name, "Present",
                             f"{name_confidence[name]}%", date_str, time_str])
        else:
            writer.writerow([name, "Absent", "-", date_str, time_str])

# ── Summary ───────────────────────────────────────────────────
absent = [s for s in all_students if s not in name_confidence]

print("\n" + "=" * 50)
print(f"  Total detected   : {len(face_locations)}")
print(f"  Recognized       : {len(name_confidence)}")
print(f"  Unknown          : {unknown}")
print(f"  Absent           : {len(absent)}")
print("=" * 50)

print("\n✅ Present:")
for name, conf in sorted(name_confidence.items()):
    flag = "⚠️ " if conf < 65 else "✅"
    print(f"   {flag} {name:<25} → {conf}%")

print("\n❌ Absent:")
for name in sorted(absent):
    print(f"   → {name}")

print(f"\nResult : {output_photo}")
print(f"CSV    : {csv_output}")