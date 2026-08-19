# recognize_yolov8.py
# YOLOv8 face detection + dlib recognition
# Detects small faces, back row, angled faces

import face_recognition
import cv2
import pickle
import numpy as np
import csv
from datetime import datetime
from ultralytics import YOLO

# ── Paths ─────────────────────────────────────────────────────
encodings_file = r"D:\dNi\scripts\encodings.pkl"
group_photo    = r"D:\dNi\test1.jpeg"# update
output_photo   = r"D:\dNi\result_yolo.jpg"
csv_output     = r"D:\dNi\attendance_yolo.csv"

TOLERANCE      = 0.48
MIN_CONFIDENCE = 52.0

# ── Load encodings ────────────────────────────────────────────
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)

all_students = sorted(set(data["names"]))
print(f"Loaded {len(data['encodings'])} encodings for {len(all_students)} students\n")

# ── Load YOLOv8 face detector ─────────────────────────────────
print("Loading YOLOv8 face detector...")
model = YOLO(r"D:\dNi\scripts\yolov8-face.pt")
print("YOLOv8 loaded\n")

# ── Load image ────────────────────────────────────────────────
print("Loading group photo...")
image_bgr = cv2.imread(group_photo)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
h, w      = image_bgr.shape[:2]
print(f"Image size: {w}x{h}\n")

# ── Detect faces with YOLOv8 ─────────────────────────────────
print("Detecting faces with YOLOv8...")
results = model(group_photo,
                conf=0.25,       # confidence threshold — lower = finds more faces
                iou=0.45,        # overlap threshold
                imgsz=1280)      # larger = finds smaller faces

# Extract bounding boxes
face_locations = []
for result in results:
    boxes = result.boxes
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        # Convert to face_recognition format (top, right, bottom, left)
        top    = max(0, y1)
        right  = min(w, x2)
        bottom = min(h, y2)
        left   = max(0, x1)
        face_locations.append((top, right, bottom, left))

print(f"YOLOv8 detected {len(face_locations)} faces\n")

# ── Encode detected faces ─────────────────────────────────────
print("Encoding detected faces...")
face_encodings = face_recognition.face_encodings(image_rgb, face_locations)
print(f"Successfully encoded {len(face_encodings)} faces\n")

# ── Recognize ─────────────────────────────────────────────────
name_confidence = {}
unknown         = 0

for enc, loc in zip(face_encodings, face_locations):
    distances  = face_recognition.face_distance(data["encodings"], enc)
    best_idx   = np.argmin(distances)
    best_dist  = distances[best_idx]
    confidence = round((1 - best_dist) * 100, 1)

    top, right, bottom, left = loc

    if best_dist < TOLERANCE and confidence >= MIN_CONFIDENCE:
        name  = data["names"][best_idx]
        color = (0, 200, 0)
        if name not in name_confidence or confidence > name_confidence[name]:
            name_confidence[name] = confidence
    else:
        name  = "Unknown"
        color = (0, 0, 255)
        unknown += 1

    label = f"{name} ({confidence}%)"
    cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
    cv2.rectangle(image_bgr, (left, bottom), (right, bottom + 25), color, cv2.FILLED)
    cv2.putText(image_bgr, label, (left + 2, bottom + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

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

print("=" * 50)
print(f"  Total faces detected : {len(face_locations)}")
print(f"  Successfully encoded : {len(face_encodings)}")
print(f"  Recognized           : {len(name_confidence)}")
print(f"  Unknown              : {unknown}")
print(f"  Absent / Missed      : {len(absent)}")
print("=" * 50)

print("\n✅ Present:")
for name, conf in sorted(name_confidence.items()):
    flag = "⚠️ " if conf < 65 else "✅"
    print(f"   {flag} {name:<25} → {conf}%")

print("\n❌ Absent:")
for name in sorted(absent):
    print(f"   → {name}")

print(f"\nResult image : {output_photo}")
print(f"Attendance   : {csv_output}")