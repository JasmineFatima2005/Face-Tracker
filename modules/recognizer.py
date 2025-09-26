from deepface import DeepFace
import numpy as np
import os
import cv2

class FaceRecognizer:
    def __init__(self):
        self.embeddings = []       # Registered embeddings
        self.visitor_ids = []      # Corresponding visitor IDs
        os.environ["DEEPFACE_HOME"] = "D:/Project/face_tracker/deepface"

    def get_embedding(self, face_img):
        if face_img is None or face_img.size == 0:
            return None
        try:
            resized = cv2.resize(face_img, (112, 112))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            result = DeepFace.represent(img_path=rgb, model_name="ArcFace", enforce_detection=False)
            if result and "embedding" in result[0]:
                emb = np.array(result[0]["embedding"], dtype=np.float32)
                return emb / np.linalg.norm(emb)  # normalize
        except Exception as e:
            print("Embedding error:", e)
        return None

    def match_embedding(self, new_emb, threshold=0.6):
        if new_emb is None:
            return None
        for idx, emb in enumerate(self.embeddings):
            similarity = np.dot(new_emb, emb)
            if similarity > threshold:
                return self.visitor_ids[idx]
        return None

    def register_new_visitor(self, new_emb, visitor_id):
        if new_emb is None:
            return
        self.embeddings.append(new_emb)
        self.visitor_ids.append(visitor_id)
