# app_multi.py — Multi-photo attendance with zone detection

from flask import Flask, request, render_template, send_file, jsonify
import face_recognition
import cv2
import pickle
import numpy as np
import csv
import os
import base64
from datetime import datetime

app = Flask(__name__)

# ── Paths ─────────────────────────────────────────────────────
ENCODINGS_FILE = r"D:\dNi\scripts\encodings.pkl"
UPLOAD_FOLDER  = r"D:\dNi\uploads"
RESULTS_FOLDER = r"D:\dNi\results"
CSV_FOLDER     = r"D:\dNi\attendance_records"

TOLERANCE      = 0.45
MIN_CONFIDENCE = 54.0

# ── Create folders ────────────────────────────────────────────
for folder in [UPLOAD_FOLDER, RESULTS_FOLDER, CSV_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# ── Load encodings ────────────────────────────────────────────
print("Loading encodings...")
with open(ENCODINGS_FILE, "rb") as f:
    data = pickle.load(f)
all_students = sorted(set(data["names"]))
print(f"Loaded {len(data['encodings'])} encodings for {len(all_students)} students\n")
print("Ready!\n")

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

# ── Process single photo ──────────────────────────────────────
def process_single(photo_path):
    image     = face_recognition.load_image_file(photo_path)
    image_bgr = cv2.imread(photo_path)
    h, w      = image.shape[:2]

    zones = [
        {"name": "front_row",  "y1": int(h*0.55), "y2": h,           "scale": 1.0, "upsample": 1},
        {"name": "middle_row", "y1": int(h*0.35), "y2": int(h*0.65), "scale": 1.5, "upsample": 1},
        {"name": "back_row",   "y1": 0,            "y2": int(h*0.50), "scale": 2.5, "upsample": 2},
    ]

    all_locations = []
    for zone in zones:
        y1    = zone["y1"]; y2 = zone["y2"]
        scale = zone["scale"]; ups = zone["upsample"]
        crop   = image[y1:y2, :, :]
        ch, cw = crop.shape[:2]
        scaled = cv2.resize(crop, (int(cw*scale), int(ch*scale)))
        locs   = face_recognition.face_locations(scaled, model="hog",
                                                  number_of_times_to_upsample=ups)
        for (top, right, bottom, left) in locs:
            all_locations.append((
                int(top/scale)+y1, int(right/scale),
                int(bottom/scale)+y1, int(left/scale)
            ))

    # Deduplicate
    unique = []
    for loc in all_locations:
        if not any(boxes_overlap(loc, k) for k in unique):
            unique.append(loc)

    # Encode + recognize
    face_encodings  = face_recognition.face_encodings(image, unique)
    name_confidence = {}

    for enc, loc in zip(face_encodings, unique):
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
            label = f"{name} ({confidence}%)"
        else:
            color = (0, 0, 255)
            label = f"Unknown ({confidence}%)"

        cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
        cv2.rectangle(image_bgr, (left, bottom), (right, bottom+25), color, cv2.FILLED)
        cv2.putText(image_bgr, label, (left+2, bottom+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

    return name_confidence, image_bgr, len(unique)

# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index_multi.html", students=all_students)

@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("photos")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No photos uploaded"}), 400

    timestamp        = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_confidence = {}
    result_images    = []
    total_detected   = 0
    photo_summaries  = []

    for idx, file in enumerate(files):
        if file.filename == "":
            continue

        photo_path = os.path.join(UPLOAD_FOLDER, f"upload_{timestamp}_{idx}.jpg")
        file.save(photo_path)

        try:
            name_conf, annotated, detected = process_single(photo_path)

            result_path = os.path.join(RESULTS_FOLDER, f"result_{timestamp}_{idx}.jpg")
            cv2.imwrite(result_path, annotated)

            with open(result_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            result_images.append(img_b64)

            for name, conf in name_conf.items():
                if name not in final_confidence or conf > final_confidence[name]:
                    final_confidence[name] = conf

            total_detected += detected
            photo_summaries.append({
                "photo"      : f"Photo {idx+1}",
                "detected"   : detected,
                "recognized" : len(name_conf)
            })

        except Exception as e:
            print(f"Error processing photo {idx+1}: {e}")
            continue

    if not result_images:
        return jsonify({"error": "Failed to process all photos"}), 500

    # Save CSV
    date_str = datetime.now().strftime("%Y-%m-%d")
    time_str = datetime.now().strftime("%H:%M:%S")
    csv_path = os.path.join(CSV_FOLDER, f"attendance_{timestamp}.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Status", "Confidence", "Date", "Time"])
        for name in all_students:
            if name in final_confidence:
                writer.writerow([name, "Present",
                                 f"{final_confidence[name]}%", date_str, time_str])
            else:
                writer.writerow([name, "Absent", "-", date_str, time_str])

    present = sorted(final_confidence.items(), key=lambda x: -x[1])
    absent  = sorted([s for s in all_students if s not in final_confidence])

    return jsonify({
        "images_b64"      : result_images,
        "total_detected"  : total_detected,
        "total_recognized": len(final_confidence),
        "unknown"         : total_detected - len(final_confidence),
        "present"         : present,
        "absent"          : absent,
        "date"            : date_str,
        "time"            : time_str,
        "timestamp"       : timestamp,
        "photo_summaries" : photo_summaries,
        "total_photos"    : len(result_images)
    })

@app.route("/download/<timestamp>")
def download(timestamp):
    csv_path = os.path.join(CSV_FOLDER, f"attendance_{timestamp}.csv")
    if os.path.exists(csv_path):
        return send_file(csv_path, as_attachment=True,
                         download_name=f"attendance_{timestamp}.csv")
    return "File not found", 404

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False)