# app.py — Flask Attendance Web App
# Upload group photo → see attendance results instantly

from flask import Flask, request, render_template, send_file, jsonify
from ultralytics import YOLO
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
YOLO_MODEL = r"D:\dNi\scripts\yolov8-face.pt"
UPLOAD_FOLDER  = r"D:\dNi\uploads"
RESULTS_FOLDER = r"D:\dNi\results"
CSV_FOLDER     = r"D:\dNi\attendance_records"

TOLERANCE      = 0.48
MIN_CONFIDENCE = 52.0

# ── Create folders ────────────────────────────────────────────
for folder in [UPLOAD_FOLDER, RESULTS_FOLDER, CSV_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# ── Load models at startup ────────────────────────────────────
print("Loading encodings...")
with open(ENCODINGS_FILE, "rb") as f:
    data = pickle.load(f)
all_students = sorted(set(data["names"]))
print(f"Loaded {len(data['encodings'])} encodings for {len(all_students)} students")

print("Loading YOLOv8...")
yolo = YOLO(YOLO_MODEL)
print("Ready!\n")

# ── Recognition function ──────────────────────────────────────
def recognize(photo_path):
    image_bgr = cv2.imread(photo_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w      = image_bgr.shape[:2]

    # Detect faces
    results        = yolo(photo_path, conf=0.25, iou=0.45, imgsz=1280)
    face_locations = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            face_locations.append((max(0,y1), min(w,x2),
                                   min(h,y2), max(0,x1)))

    # Encode and recognize
    face_encodings  = face_recognition.face_encodings(image_rgb, face_locations)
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
        cv2.rectangle(image_bgr, (left, bottom), (right, bottom+25), color, cv2.FILLED)
        cv2.putText(image_bgr, label, (left+2, bottom+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)

    # Save result image
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path  = os.path.join(RESULTS_FOLDER, f"result_{timestamp}.jpg")
    cv2.imwrite(result_path, image_bgr)

    # Save CSV
    date_str = datetime.now().strftime("%Y-%m-%d")
    time_str = datetime.now().strftime("%H:%M:%S")
    csv_path = os.path.join(CSV_FOLDER, f"attendance_{timestamp}.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Status", "Confidence", "Date", "Time"])
        for name in all_students:
            if name in name_confidence:
                writer.writerow([name, "Present",
                                 f"{name_confidence[name]}%", date_str, time_str])
            else:
                writer.writerow([name, "Absent", "-", date_str, time_str])

    # Convert result image to base64 for display
    with open(result_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")

    present = sorted(name_confidence.items(), key=lambda x: -x[1])
    absent  = sorted([s for s in all_students if s not in name_confidence])

    return {
        "image_b64"       : img_base64,
        "total_detected"  : len(face_locations),
        "total_recognized": len(name_confidence),
        "unknown"         : unknown,
        "present"         : present,
        "absent"          : absent,
        "date"            : date_str,
        "time"            : time_str,
        "csv_path"        : csv_path,
        "timestamp"       : timestamp
    }

# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", students=all_students)

@app.route("/upload", methods=["POST"])
def upload():
    if "photo" not in request.files:
        return jsonify({"error": "No photo uploaded"}), 400

    file = request.files["photo"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # Save uploaded photo
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    photo_path  = os.path.join(UPLOAD_FOLDER, f"upload_{timestamp}.jpg")
    file.save(photo_path)

    try:
        result = recognize(photo_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/download/<timestamp>")
def download(timestamp):
    csv_path = os.path.join(CSV_FOLDER, f"attendance_{timestamp}.csv")
    if os.path.exists(csv_path):
        return send_file(csv_path, as_attachment=True,
                         download_name=f"attendance_{timestamp}.csv")
    return "File not found", 404

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)