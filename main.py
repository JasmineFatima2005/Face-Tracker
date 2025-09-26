import cv2
import os
import datetime
import json
from ultralytics import YOLO

# Add modules folder to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "modules"))

from recognizer import FaceRecognizer
from cleanup import cleanup_snapshots
from database.logger import VisitorLogger

# -------------------------------
# Cleanup old snapshots
cleanup_snapshots(days=7)

# -------------------------------
# Base folder for snapshots
base_folder = "output/snapshots"
os.makedirs(base_folder, exist_ok=True)

# -------------------------------
# Load config
config_path = "config.json"
if not os.path.exists(config_path):
    with open(config_path, "w") as f:
        json.dump({"frames_skip": 2, "similarity_threshold": 0.9}, f, indent=4)  # stricter threshold

with open(config_path, "r") as f:
    config = json.load(f)
frames_skip = config.get("frames_skip", 2)
similarity_threshold = config.get("similarity_threshold", 0.9)

# -------------------------------
# Load YOLO model
yolo_model_path = "D:/Project/face_tracker/models/yolov8n-face-lindevs.pt"
if not os.path.exists(yolo_model_path):
    print("YOLO model not found:", yolo_model_path)
    exit()
model = YOLO(yolo_model_path)

# -------------------------------
# Video input
video_path = "D:/Project/face_tracker/videos/input.mp4"
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Cannot open video file:", video_path)
    exit()

# -------------------------------
# Initialize recognizer, logger, counters
recognizer = FaceRecognizer()
logger = VisitorLogger()
visitor_counter = 1
active_visitors = {}

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % frames_skip != 0:
        continue

    frame = cv2.resize(frame, (1280, 720))

    # -------------------------------
    # Detect faces
    results = model(frame)
    faces = []
    for r in results:
        for box in r.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            faces.append((x1, y1, x2, y2))

    current_frame_ids = []

    # -------------------------------
    # Recognize & log visitors
    for (x1, y1, x2, y2) in faces:
        face_img = frame[y1:y2, x1:x2]
        embedding = recognizer.get_embedding(face_img)
        if embedding is None:
            print("Skipping face: embedding is None")
            continue

        matched_id = recognizer.match_embedding(embedding, threshold=similarity_threshold)
        if matched_id:
            visitor_id = matched_id
            print(f"Existing visitor detected: {visitor_id}")
        else:
            visitor_id = visitor_counter
            recognizer.register_new_visitor(embedding, visitor_id)
            print(f"New visitor detected: {visitor_id}")
            visitor_counter += 1

            # Save snapshot
            today = datetime.date.today().strftime("%Y-%m-%d")
            folder_path = os.path.join(base_folder, today)
            os.makedirs(folder_path, exist_ok=True)
            snapshot_path = os.path.join(folder_path, f"entry_{visitor_id}.jpg")
            cv2.imwrite(snapshot_path, face_img)
            logger.log_event(visitor_id, "entry", snapshot_path)

        current_frame_ids.append(visitor_id)
        active_visitors[visitor_id] = frame.copy()

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Visitor {visitor_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # -------------------------------
    # Detect exits
    for vid in list(active_visitors.keys()):
        if vid not in current_frame_ids:
            today = datetime.date.today().strftime("%Y-%m-%d")
            folder_path = os.path.join(base_folder, today)
            os.makedirs(folder_path, exist_ok=True)
            snapshot_path = os.path.join(folder_path, f"exit_{vid}.jpg")
            cv2.imwrite(snapshot_path, active_visitors[vid])
            logger.log_event(vid, "exit", snapshot_path)
            del active_visitors[vid]

    # -------------------------------
    # Display visitor count
    cv2.putText(frame, f"Unique Visitors: {len(recognizer.visitor_ids)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Visitor Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
