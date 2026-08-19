# recognize_with_zones.py
# Splits image into zones and processes each separately
# Best solution for classrooms with multiple rows

import face_recognition
import cv2
import pickle
import numpy as np
import csv
from datetime import datetime

# ── Paths ─────────────────────────────────────────────────────
encodings_file = r"D:\dNi\scripts\encodings.pkl"
group_photo    = r"D:\dNi\test1.jpeg"# update path
output_photo   = r"D:\dNi\result_zones.jpg"
csv_output     = r"D:\dNi\attendance.csv"

TOLERANCE      = 0.45
MIN_CONFIDENCE = 54.0

# ── Load ──────────────────────────────────────────────────────
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)

all_students = sorted(set(data["names"]))
print(f"Loaded {len(data['encodings'])} encodings for {len(all_students)} students\n")

image     = face_recognition.load_image_file(group_photo)
image_bgr = cv2.imread(group_photo)
h, w      = image.shape[:2]
print(f"Image size: {w}x{h}\n")

# ── Define zones based on your classroom layout ───────────────
# Adjust these percentages by looking at your photo
# Front row  → bottom 50% of image
# Middle row → middle 30%
# Back row   → top 40%

zones = [
    {"name": "front_row",  "y1": int(h * 0.55), "y2": h,            "scale": 1.0, "upsample": 1},
    {"name": "middle_row", "y1": int(h * 0.35), "y2": int(h * 0.65),"scale": 1.5, "upsample": 1},
    {"name": "back_row",   "y1": 0,              "y2": int(h * 0.50),"scale": 2.5, "upsample": 2},
]

# ── Overlap check ─────────────────────────────────────────────
def boxes_overlap(b1, b2, threshold=0.35):
    t1, r1, b1_, l1 = b1
    t2, r2, b2_, l2 = b2
    it = max(t1, t2); il = max(l1, l2)
    ib = min(b1_, b2_); ir = min(r1, r2)
    if ib < it or ir < il: return False
    ia = (ib - it) * (ir - il)
    ua = (b1_ - t1)*(r1 - l1) + (b2_ - t2)*(r2 - l2) - ia
    return (ia/ua) > threshold if ua > 0 else False

# ── Process each zone ─────────────────────────────────────────
all_locations = []

for zone in zones:
    y1    = zone["y1"]
    y2    = zone["y2"]
    scale = zone["scale"]
    ups   = zone["upsample"]
    name  = zone["name"]

    # Crop zone from image
    crop   = image[y1:y2, :, :]
    ch, cw = crop.shape[:2]

    # Upscale crop
    scaled = cv2.resize(crop, (int(cw * scale), int(ch * scale)))

    # Detect faces in this zone
    locs = face_recognition.face_locations(scaled, model="hog",
                                            number_of_times_to_upsample=ups)

    # Convert coordinates back to full image space
    zone_faces = []
    for (top, right, bottom, left) in locs:
        top    = int(top    / scale) + y1
        right  = int(right  / scale)
        bottom = int(bottom / scale) + y1
        left   = int(left   / scale)
        zone_faces.append((top, right, bottom, left))

    print(f"Zone '{name}' → {len(zone_faces)} faces found")
    all_locations.extend(zone_faces)

# ── Deduplicate ───────────────────────────────────────────────
unique_locations = []
for loc in all_locations:
    if not any(boxes_overlap(loc, k) for k in unique_locations):
        unique_locations.append(loc)

print(f"\nTotal unique faces: {len(unique_locations)}\n")

# ── Recognize ─────────────────────────────────────────────────
face_encodings  = face_recognition.face_encodings(image, unique_locations)
name_confidence = {}
unknown         = 0

for enc, loc in zip(face_encodings, unique_locations):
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

# ── Draw zone boundaries (visual debug) ──────────────────────
zone_colors = [(255, 165, 0), (0, 165, 255), (255, 0, 255)]
for zone, color in zip(zones, zone_colors):
    cv2.line(image_bgr, (0, zone["y1"]), (w, zone["y1"]), color, 2)
    cv2.putText(image_bgr, zone["name"], (10, zone["y1"] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

cv2.imwrite(output_photo, image_bgr)

# ── Save CSV ──────────────────────────────────────────────────
date_str = datetime.now().strftime("%Y-%m-%d")
time_str = datetime.now().strftime("%H:%M:%S")

with open(csv_output, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "Status", "Confidence", "Date", "Time"])
    for name in all_students:
        if name in name_confidence:
            writer.writerow([name, "Present", f"{name_confidence[name]}%", date_str, time_str])
        else:
            writer.writerow([name, "Absent", "-", date_str, time_str])

# ── Summary ───────────────────────────────────────────────────
absent = [s for s in all_students if s not in name_confidence]

print("=" * 50)
print(f"  Total faces detected : {len(unique_locations)}")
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

print(f"\nResult saved to : {output_photo}")
print(f"Attendance CSV  : {csv_output}")