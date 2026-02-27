import cv2
import face_recognition
import os
import numpy as np
import csv

DATA_DIR = 'face_data'
CSV_PATH = 'employees.csv'

def load_known_faces():
    known_encodings, known_ids, id_name_map = [], [], {}
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, 'r') as f:
            for row in csv.reader(f):
                if row: id_name_map[row[0]] = row[1]
    
    if os.path.exists(DATA_DIR):
        for file in os.listdir(DATA_DIR):
            if file.endswith(".jpg"):
                emp_id = file.split('.')[0]
                img = face_recognition.load_image_file(os.path.join(DATA_DIR, file))
                enc = face_recognition.face_encodings(img)
                if enc:
                    known_encodings.append(enc[0])
                    known_ids.append(emp_id)
    return known_encodings, known_ids, id_name_map

def recognize_frame(frame, known_encodings, known_ids, id_name_map):
    # Downsample for speed
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locs = face_recognition.face_locations(rgb_small, model="hog")
    face_encs = face_recognition.face_encodings(rgb_small, face_locs)

    detected_name = None
    for (top, right, bottom, left), face_enc in zip(face_locs, face_encs):
        name = "Unknown"
        if known_encodings:
            matches = face_recognition.compare_faces(known_encodings, face_enc, tolerance=0.5)
            if True in matches:
                idx = np.argmin(face_recognition.face_distance(known_encodings, face_enc))
                name = id_name_map.get(known_ids[idx], "Unknown")
                detected_name = name

        # DRAW THE BOX AND NAME (Rescale coordinates by 2 because we used 0.5 fx)
        top *= 2; right *= 2; bottom *= 2; left *= 2
        cv2.rectangle(frame, (left, top), (right, bottom), (59, 130, 246), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
    
    return frame, detected_name

def register_employee(camera, emp_id, name):
    if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)
    for _ in range(10): camera.read() # Let camera auto-focus/exposure
    ret, frame = camera.read()
    if not ret: return "Capture Failed"
    cv2.imwrite(os.path.join(DATA_DIR, f"{emp_id}.jpg"), frame)
    with open(CSV_PATH, 'a', newline='') as f:
        csv.writer(f).writerow([emp_id, name])
    return f"Registered {name}"

def delete_employee(emp_id):
    p = os.path.join(DATA_DIR, f"{emp_id}.jpg")
    if os.path.exists(p): os.remove(p)
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, 'r') as f:
            rows = [r for r in csv.reader(f) if r[0] != emp_id]
        with open(CSV_PATH, 'w', newline='') as f:
            csv.writer(f).writerows(rows)
    return "Deleted"