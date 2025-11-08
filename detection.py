import cv2
from ultralytics import YOLO

class FaceDetector:
    """Handles detection of faces or persons using YOLOv8."""

    def __init__(self, model_path="yolov8n.pt", confidence_threshold=0.45):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold

        print(f"Loading YOLOv8 model from {model_path}...")
        try:
            self.model = YOLO(model_path)
            print(f"✅ YOLOv8 model loaded successfully: {model_path}")
        except Exception as e:
            print(f"❌ Failed to load YOLOv8 model: {e}")
            raise

    # ----------------------------------------------------------------------
    def detect_faces(self, frame):
        """Run detection on a single frame and return bounding boxes."""
        try:
            results = self.model(frame, verbose=False)
        except Exception as e:
            print(f"❌ Detection error: {e}")
            return []

        boxes = []
        for result in results:
            for box in result.boxes:
                conf = float(box.conf)
                if conf < self.confidence_threshold:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                boxes.append((x1, y1, x2, y2, conf))
        return boxes

    # ----------------------------------------------------------------------
    def draw_detections(self, frame, boxes, ids=None):
        """Draw detection boxes and IDs with bold text and thicker lines."""
        if not boxes:
            return frame

        for i, (x1, y1, x2, y2, conf) in enumerate(boxes):
            # Color and label setup
            color = (0, 255, 0)  # bright green
            label = ids[i] if ids and i < len(ids) else f"ID {(i + 1):03d}"

            # Draw solid background for text
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2
            )
            # Ensure background box doesn't go off-screen
            text_y1 = max(y1 - text_h - 8, 0)
            cv2.rectangle(frame, (x1, text_y1), (x1 + text_w, y1), color, -1)

            # Draw bounding box (thicker)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)

            # Draw text with black color for visibility
            cv2.putText(
                frame,
                label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_DUPLEX,
                1.0,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        return frame
