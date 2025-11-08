import os
import cv2
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional
import numpy as np


class EventLogger:
    def __init__(self, log_dir: str = "logs/"):
        self.log_dir = Path(log_dir)
        self.entries_dir = self.log_dir / "entries"
        self.exits_dir = self.log_dir / "exits"
        self.events_log_file = self.log_dir / "events.log"

        self._setup_directories()
        self._setup_file_logger()

    def _setup_directories(self):
        """Create necessary directories for logging."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.entries_dir.mkdir(parents=True, exist_ok=True)
        self.exits_dir.mkdir(parents=True, exist_ok=True)

    def _setup_file_logger(self):
        """Setup file logger for events."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.events_log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger('EventLogger')

    def _get_date_folder(self, base_dir: Path) -> Path:
        """Get or create a folder for today's date."""
        today = datetime.now().strftime("%Y-%m-%d")
        date_folder = base_dir / today
        date_folder.mkdir(parents=True, exist_ok=True)
        return date_folder

    def save_face_image(self, face_image: np.ndarray, face_id: int, event_type: str) -> str:
        """
        Save a cropped face image to the appropriate directory.

        Args:
            face_image: The cropped face image (numpy array)
            face_id: The unique face ID
            event_type: Either 'ENTRY' or 'EXIT'

        Returns:
            Path to the saved image
        """
        if event_type.upper() == 'ENTRY':
            base_dir = self.entries_dir
        elif event_type.upper() == 'EXIT':
            base_dir = self.exits_dir
        else:
            raise ValueError(f"Invalid event_type: {event_type}. Must be 'ENTRY' or 'EXIT'")

        date_folder = self._get_date_folder(base_dir)

        timestamp = datetime.now().strftime("%H-%M-%S-%f")
        filename = f"face_{face_id:04d}_{timestamp}.jpg"
        filepath = date_folder / filename

        cv2.imwrite(str(filepath), face_image)

        relative_path = filepath.relative_to(self.log_dir.parent)
        return str(relative_path)

    def log_entry(self, face_id: int, timestamp: Optional[datetime] = None):
        """Log an entry event."""
        if timestamp is None:
            timestamp = datetime.now()

        time_str = timestamp.strftime("%H:%M:%S")
        message = f"[ENTRY] Face ID {face_id:03d} detected at {time_str}"
        self.logger.info(message)

    def log_exit(self, face_id: int, timestamp: Optional[datetime] = None):
        """Log an exit event."""
        if timestamp is None:
            timestamp = datetime.now()

        time_str = timestamp.strftime("%H:%M:%S")
        message = f"[EXIT] Face ID {face_id:03d} exited at {time_str}"
        self.logger.info(message)

    def log_visitor_count(self, count: int):
        """Log the current unique visitor count."""
        message = f"Total Unique Visitors: {count}"
        self.logger.info(message)

    def log_system_event(self, message: str, level: str = "INFO"):
        """Log a system event."""
        if level.upper() == "INFO":
            self.logger.info(f"[SYSTEM] {message}")
        elif level.upper() == "WARNING":
            self.logger.warning(f"[SYSTEM] {message}")
        elif level.upper() == "ERROR":
            self.logger.error(f"[SYSTEM] {message}")
        elif level.upper() == "DEBUG":
            self.logger.debug(f"[SYSTEM] {message}")

    def log_recognition(self, face_id: int, confidence: float):
        """Log a face recognition event."""
        message = f"[RECOGNITION] Face ID {face_id:03d} recognized with confidence {confidence:.2f}"
        self.logger.info(message)

    def log_registration(self, face_id: int):
        """Log a new face registration."""
        message = f"[REGISTRATION] New face registered with ID {face_id:03d}"
        self.logger.info(message)

    def log_frame_processing(self, frame_num: int, faces_detected: int):
        """Log frame processing statistics."""
        message = f"[PROCESSING] Frame {frame_num}: {faces_detected} face(s) detected"
        self.logger.debug(message)

    def log_stats(self, stats: dict):
        """Log daily statistics."""
        message = (
            f"[STATS] Today's Summary - "
            f"Visitors: {stats.get('visitors_today', 0)}, "
            f"Entries: {stats.get('entries_today', 0)}, "
            f"Exits: {stats.get('exits_today', 0)}"
        )
        self.logger.info(message)
