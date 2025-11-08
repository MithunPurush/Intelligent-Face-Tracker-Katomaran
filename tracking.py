from deep_sort_realtime.deepsort_tracker import DeepSort

class FaceTracker:
    """Handles face tracking using DeepSort."""

    def __init__(self, max_age=30, n_init=3):
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nms_max_overlap=1.0,
            max_cosine_distance=0.3,
            nn_budget=None,
            override_track_class=None,
            embedder="mobilenet",
            half=True,
            bgr=True
        )
        print("✅ DeepSort Tracker initialized successfully.")

    def update_tracks(self, detections, frame):
        """Update DeepSort tracker with YOLO detections."""
        if not detections:
            return []

        # Convert YOLO boxes (x1,y1,x2,y2,conf) -> DeepSort format (x,y,w,h,conf)
        det_for_tracker = []
        for det in detections:
            x1, y1, x2, y2, conf = det
            w, h = x2 - x1, y2 - y1
            det_for_tracker.append(([x1, y1, w, h], conf, "face"))

        tracks = self.tracker.update_tracks(det_for_tracker, frame=frame)
        tracked_objects = []

        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            tracked_objects.append((x1, y1, x2, y2, t.track_id))

        return tracked_objects
