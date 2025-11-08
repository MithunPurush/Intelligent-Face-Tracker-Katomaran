import cv2
import json
import sys
import time
from typing import Dict

from detection import FaceDetector
from recognition import FaceRecognizer
from tracking import FaceTracker
from database import FaceDatabase
from logger import EventLogger


class IntelligentFaceTracker:
    def __init__(self, config_path: str = "config.json"):
        print("=" * 60)
        print("Intelligent Face Tracker - Katomaran")
        print("=" * 60)

        self.config = self._load_config(config_path)

        print("\n[1/6] Initializing Database...")
        self.db = FaceDatabase(self.config['db_path'])

        print("[2/6] Initializing Logger...")
        self.logger = EventLogger(self.config['log_dir'])

        print("[3/6] Loading Face Detector (YOLOv8)...")
        self.detector = FaceDetector(
            model_path=self.config.get('detection_model', 'yolov8n-face-lindevs.pt'),
            confidence_threshold=self.config.get('face_detection_confidence', 0.5)
        )

        print("[4/6] Loading Face Recognizer (InsightFace)...")
        self.recognizer = FaceRecognizer(
            db=self.db,
            logger=self.logger,
            model_name=self.config.get('face_model', 'buffalo_l'),
            recognition_threshold=self.config.get('face_recognition_threshold', 0.6)
        )

        print("[5/6] Loading Face Tracker (DeepSort)...")
        self.tracker = FaceTracker(
            max_age=self.config.get('max_track_age', 30),
            n_init=self.config.get('min_track_hits', 3)
        )

        print("[6/6] Loading Known Faces from Database...")
        known_faces = self.db.get_all_faces()
        self.recognizer.load_known_faces(known_faces)

        self.skip_frames = self.config.get('skip_frames', 5)
        self.frame_count = 0
        self.active_faces = set()

        print("\n System Initialized Successfully")
        print("=" * 60 + "\n")

    def _load_config(self, config_path: str) -> Dict:
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Config file not found: {config_path}")
            return {
                'video_path': 'sample_video.mp4',
                'db_path': 'visitors.db',
                'skip_frames': 5,
                'log_dir': 'logs/',
                'face_detection_confidence': 0.5,
                'face_recognition_threshold': 0.6,
                'max_track_age': 30,
                'min_track_hits': 3
            }

    def process_video(self):
        """Main video processing loop."""
        video_source = self.config.get('video_path', 'sample_video.mp4')

        if video_source == "0" or str(video_source).isdigit():
            cap = cv2.VideoCapture(int(video_source))
            print(f"Opening webcam (ID: {video_source})...")
        else:
            cap = cv2.VideoCapture(video_source)
            print(f" Opening video file: {video_source}")

        if not cap.isOpened():
            print("Error: Could not open video source.")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        print(f"FPS: {fps}, Total Frames: {total_frames if total_frames else 'Live Stream'}")

        cv2.namedWindow("Intelligent Face Tracker", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Intelligent Face Tracker", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("\nEnd of video or camera stream.")
                    break

                self.frame_count += 1
                if self.frame_count % self.skip_frames != 0:
                    continue

                start_time = time.time()
                processed_frame = self._process_frame(frame)
                end_time = time.time()

                fps_display = 1 / (end_time - start_time + 1e-6)
                cv2.putText(processed_frame, f"FPS: {fps_display:.1f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                cv2.imshow("Intelligent Face Tracker", processed_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nStopping (user pressed 'q')...")
                    break

        except KeyboardInterrupt:
            print("\nStopping manually...")

        finally:
            cap.release()
            cv2.destroyAllWindows()
            stats = self.db.get_today_stats()
            print("\n" + "=" * 60)
            print("Session Summary")
            print("=" * 60)
            print(f"Total Unique Visitors: {stats['unique_visitors']}")
            print(f"Today's Entries: {stats['entries_today']}")
            print(f"Today's Exits: {stats['exits_today']}")
            print("=" * 60)

    def _process_frame(self, frame):
        """Detect, recognize, and track faces."""
        detections = self.detector.detect_faces(frame)
        tracked_objects = self.tracker.update_tracks(detections, frame)

        if not tracked_objects:
            return frame

        current_ids = []

        for track in tracked_objects:
            if not isinstance(track, (list, tuple)) or len(track) != 5:
                continue

            x1, y1, x2, y2, track_id = track
            face_id = self.recognizer.recognize_or_register(frame, (x1, y1, x2, y2), track_id)

            if face_id:
                current_ids.append(face_id)
                if face_id not in self.active_faces:
                    self.db.add_visit(face_id)
                    self.logger.log_entry(face_id)
                    self.active_faces.add(face_id)
                    print(f"[ENTRY] Face ID {face_id} entered.")

        # Handle exits
        exiting = [fid for fid in self.active_faces if fid not in current_ids]
        for fid in exiting:
            self.db.add_exit(fid)
            self.logger.log_exit(fid)
            self.active_faces.remove(fid)
            print(f"[EXIT] Face ID {fid} exited.")

        # Draw bounding boxes
        display_ids = [f"ID {fid:03d}" for fid in current_ids]
        frame = self.detector.draw_detections(frame, detections, display_ids)
        return frame

    def run(self):
        self.process_video()


def main():
    config_path = "config.json"
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    tracker = IntelligentFaceTracker(config_path)
    tracker.run()


if __name__ == "__main__":
    main()
    
    print("Successfully done")
