import numpy as np
import cv2
from insightface.app import FaceAnalysis


class FaceRecognizer:
    """Handles face recognition and new face registration."""

    def __init__(self, db, logger, model_name="buffalo_l", recognition_threshold=0.6):
        self.db = db
        self.logger = logger
        self.model_name = model_name
        self.recognition_threshold = recognition_threshold

        print(f"Loading InsightFace model '{self.model_name}'...")
        self.app = FaceAnalysis(name=self.model_name)
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        print(f"InsightFace model '{self.model_name}' loaded successfully.")

        self.known_faces = {}  # face_id: embedding
        self.registered_tracks = {}  # track_id: face_id

    def get_embedding(self, face_crop):
        """Generate face embedding from cropped image."""
        try:
            faces = self.app.get(face_crop)
            if len(faces) == 0:
                return None
            return faces[0].embedding
        except Exception as e:
            print(f"[ERROR] Embedding generation failed: {e}")
            return None

    def load_known_faces(self, faces_from_db):
        """Load existing faces from the database."""
        print(f"Loading {len(faces_from_db)} known faces...")
        for row in faces_from_db:
            face_id, embedding_blob, _ = row
            embedding = np.frombuffer(embedding_blob, dtype=np.float32)
            self.known_faces[face_id] = embedding
        print(f"Loaded {len(self.known_faces)} known faces.")

    def recognize_or_register(self, frame, bbox, track_id):
        """Recognize known faces or register new ones."""
        x1, y1, x2, y2 = map(int, bbox)
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return None

        embedding = self.get_embedding(face_crop)
        if embedding is None:
            return None

        best_match_id = None
        best_score = 1e9

        for known_id, known_embedding in self.known_faces.items():
            dist = np.linalg.norm(embedding - known_embedding)
            if dist < self.recognition_threshold and dist < best_score:
                best_score = dist
                best_match_id = known_id

        # If matched with a known face
        if best_match_id is not None:
            self.registered_tracks[track_id] = best_match_id
            return best_match_id

        # If no match found, register new face
        if track_id not in self.registered_tracks:
            face_id = self.db.add_face(embedding.tobytes())
            self.known_faces[face_id] = embedding
            self.registered_tracks[track_id] = face_id
            print(f"[NEW FACE] Registered new Face ID {face_id}")
            return face_id
        else:
            return self.registered_tracks[track_id]
