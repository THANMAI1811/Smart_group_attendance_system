# Multi-photo attendance: Upload 1 or more group photos
# Merges results, no duplicate names, saves to CSV

import face_recognition
import cv2
import pickle
import numpy as np
import os
import csv
from datetime import datetime

# ── Paths ────────────────────────────────────────────────────
encodings_file = r"D:\dNi\scripts\encodings.pkl"
photos_folder  = r"D:\dNi\group_photos"      # put all your group photos here
output_folder  = r"D:\dNi\results"
csv_output     = r"D:\dNi\results\attendance.csv"

TOLERANCE      = 0.38
MIN_CONFIDENCE = 63.0

# ── Setup ────────────────────────────────────────────────────
os.makedirs(output_folder, exist_ok=True)
os.makedirs(photos_folder, exist_ok=True)

# Load encodings
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)

all_students = sorted(set(data["names"]))
print(f"Loaded {len(data['encodings'])} encodings for {len(all_students)} students\n")

# ── Get all photos from folder ───────────────────────────────
photo_files = [f for f in os.listdir(photos_folder)
               if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if not photo_files:
    print(f"❌ No photos found in {photos_folder}")
    print("   Put your group photos there and run again.")
    exit()

print(f"Found {len(photo_files)} photo(s) to process\n")

# ── Helper: overlap check ────────────────────────────────────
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

# ── Helper: recognize one photo ──────────────────────────────
def process_photo(photo_path, output_path):
    image     = face_recognition.load_image_file(photo_path)
    image_bgr = cv2.imread(photo_path)
    h, w      = image.shape[:2]

    # Multi-scale detection
    all_locations = []
    for scale in [1.0, 1.5, 2.0]:
        scaled = cv2.resize(image, (int(w * scale), int(h * scale)))
        locs   = face_recognition.face_locations(scaled, model="hog",
                                                  number_of_times_to_upsample=2)
        for (top, right, bottom, left) in locs:
            all_locations.append((int(top / scale), int(right / scale),
                                  int(bottom / scale), int(left / scale)))

    # Deduplicate boxes
    unique = []
    for loc in all_locations:
        if not any(boxes_overlap(loc, k) for k in unique):
            unique.append(loc)

    # Encode and recognize
    encodings  = face_recognition.face_encodings(image, unique)
    recognized = {}   # name → confidence (keeps highest)
    unknown    = 0

    for enc, loc in zip(encodings, unique):
        distances  = face_recognition.face_distance(data["encodings"], enc)
        best_idx   = np.argmin(distances)
        best_dist  = distances[best_idx]
        confidence = round((1 - best_dist) * 100, 1)

        top, right, bottom, left = loc

        if best_dist < TOLERANCE and confidence >= MIN_CONFIDENCE:
            name  = data["names"][best_idx]
            color = (0, 200, 0)

            # Keep highest confidence if same person detected twice
            if name not in recognized or confidence > recognized[name]:
                recognized[name] = confidence
        else:
            color = (0, 0, 255)
            unknown += 1

        # Draw box
        label = (f"{data['names'][best_idx]} ({confidence}%)"
                 if best_dist < TOLERANCE and confidence >= MIN_CONFIDENCE
                 else f"Unknown ({confidence}%)")

        cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
        cv2.rectangle(image_bgr, (left, bottom), (right, bottom + 25), color, cv2.FILLED)
        cv2.putText(image_bgr, label, (left + 2, bottom + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    cv2.imwrite(output_path, image_bgr)
    return recognized, len(unique), unknown

# ── Process all photos ───────────────────────────────────────
final_recognized = {}   # name → highest confidence across all photos

for idx, photo_file in enumerate(photo_files):
    photo_path  = os.path.join(photos_folder, photo_file)
    output_path = os.path.join(output_folder, f"result_{photo_file}")

    print(f"[{idx+1}/{len(photo_files)}] Processing: {photo_file}")
    recognized, total_faces, unknown = process_photo(photo_path, output_path)

    print(f"   → {total_faces} faces detected, "
          f"{len(recognized)} recognized, {unknown} unknown")

    # Merge — keep highest confidence per student across photos
    for name, conf in recognized.items():
        if name not in final_recognized or conf > final_recognized[name]:
            final_recognized[name] = conf

# ── Final attendance ─────────────────────────────────────────
date_str = datetime.now().strftime("%Y-%m-%d")
time_str = datetime.now().strftime("%H:%M:%S")

with open(csv_output, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "Status", "Confidence", "Date", "Time"])
    for name in all_students:
        if name in final_recognized:
            writer.writerow([name, "Present",
                             f"{final_recognized[name]}%", date_str, time_str])
        else:
            writer.writerow([name, "Absent", "-", date_str, time_str])

# ── Summary ──────────────────────────────────────────────────
absent = [s for s in all_students if s not in final_recognized]

print("\n" + "=" * 50)
print(f"  Photos processed     : {len(photo_files)}")
print(f"  Total present        : {len(final_recognized)}")
print(f"  Total absent         : {len(absent)}")
print(f"  Date                 : {date_str}  {time_str}")
print("=" * 50)

print("\n✅ Present:")
for name, conf in sorted(final_recognized.items()):
    print(f"   → {name:<25} ({conf}%)")

print("\n❌ Absent:")
for name in sorted(absent):
    print(f"   → {name}")

print(f"\nResult images saved to : {output_folder}")
print(f"Attendance CSV saved to: {csv_output}")