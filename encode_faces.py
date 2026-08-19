# Step 5: Generate face encodings from augmented dataset
# Run this once — produces encodings.pkl used for recognition

import face_recognition
import os
import pickle
from PIL import Image
import numpy as np

dataset_path = r"D:\dNi\dataAugmentation"
output_file  = r"D:\dNi\scripts\encodings.pkl"

known_encodings = []
known_names     = []

students = os.listdir(dataset_path)
total_students = len(students)

print(f"Found {total_students} students\n")

for idx, student_name in enumerate(students):
    folder = os.path.join(dataset_path, student_name)
    if not os.path.isdir(folder):
        continue

    img_files = [f for f in os.listdir(folder)
                 if f.lower().endswith(('.jpg', '.png'))]

    success = 0
    failed  = 0

    for img_file in img_files:
        img_path = os.path.join(folder, img_file)

        try:
            # Load image
            image = face_recognition.load_image_file(img_path)

            # Get encodings
            encodings = face_recognition.face_encodings(image)

            if len(encodings) == 1:
                known_encodings.append(encodings[0])
                known_names.append(student_name)
                success += 1
            else:
                failed += 1

        except Exception as e:
            print(f"  Error: {img_file} — {e}")
            failed += 1

    print(f"[{idx+1}/{total_students}] {student_name:<20} → encoded: {success}  failed: {failed}")

# Save encodings
with open(output_file, "wb") as f:
    pickle.dump({"encodings": known_encodings, "names": known_names}, f)

print(f"\nTotal encodings saved : {len(known_encodings)}")
print(f"Saved to              : {output_file}")