# Intelligent Face Tracker – Visitor Analytics System
## 🎬 Demo Video
You can watch the working demo of this project here:  
👉 [Face Tracker Demo - Google Drive Link](https://drive.google.com/file/d/18loQDb8OvP7K1zQW_NEx2emABGI-Glfr/view?usp=drive_link)

---

**Note:**  
The video might appear slightly slow due to hardware limitations during recording.
# Intelligent Face Tracker – Visitor Analytics System
## Overview

This project combines state-of-the-art computer vision technologies to create a comprehensive face tracking and visitor management system. It's designed for scenarios like retail analytics, office attendance monitoring, event management, and security applications.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        VIDEO STREAM                          │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                    FACE DETECTION                            │
│                  (YOLOv8 - detection.py)                     │
│         • Real-time face detection                           │
│         • Bounding box extraction                            │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                    FACE TRACKING                             │
│                (DeepSort - tracking.py)                      │
│         • Track faces across frames                          │
│         • Assign unique track IDs                            │
│         • Detect entry/exit events                           │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                  FACE RECOGNITION                            │
│              (InsightFace - recognition.py)                  │
│         • Generate facial embeddings                         │
│         • Match against known faces                          │
│         • Register new faces                                 │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   DATA PERSISTENCE                           │
│      Database (database.py) + Logger (logger.py)             │
│         • Store face embeddings                              │
│         • Log entry/exit events                              │
│         • Save cropped face images                           │
│         • Track visitor statistics                           │
└─────────────────────────────────────────────────────────────┘
```

## Features

- **Real-time Face Detection**: Uses YOLOv8 for fast and accurate face detection
- **Face Recognition**: Employs InsightFace/ArcFace for robust facial recognition
- **Multi-Object Tracking**: Implements DeepSort for tracking faces across frames
- **Automatic Registration**: New faces are automatically registered and assigned unique IDs
- **Event Logging**: Records all entry and exit events with timestamps
- **Image Archival**: Saves cropped face images organized by date and event type
- **Unique Visitor Counting**: Accurately tracks unique visitors without double-counting
- **Database Storage**: Uses SQLite for persistent storage of faces and events
- **Configurable Parameters**: Easy configuration through JSON file

## Project Structure

```
intelligent-face-tracker/
│
├── main.py              # Main orchestration script
├── detection.py         # YOLOv8 face detection module
├── recognition.py       # InsightFace recognition module
├── tracking.py          # DeepSort tracking module
├── database.py          # SQLite database management
├── logger.py            # Event logging and image storage
├── config.json          # Configuration parameters
├── requirements.txt     # Python dependencies
├── README.md            # This file
│
├── logs/                # Log directory (auto-created)
│   ├── entries/         # Entry event images
│   │   └── YYYY-MM-DD/
│   ├── exits/           # Exit event images
│   │   └── YYYY-MM-DD/
│   └── events.log       # Text log of all events
│
└── visitors.db          # SQLite database (auto-created)
```

## Installation

### Prerequisites

- Python 3.8 or higher
- Webcam or video file for testing

### Setup Steps

1. **Clone or download the project**:
```bash
cd intelligent-face-tracker
```

2. **Create a virtual environment (recommended)**:
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download InsightFace models** (first run will download automatically):
```bash
# Models will be downloaded to ~/.insightface/models/
# This happens automatically on first run
```

5. **Prepare your video source**:
   - For webcam: Set `"video_path": "0"` in config.json
   - For video file: Set `"video_path": "path/to/video.mp4"` in config.json

## Configuration

Edit `config.json` to customize the system behavior:

```json
{
  "video_path": "sample_video.mp4",
  "db_path": "visitors.db",
  "skip_frames": 5,
  "log_dir": "logs/",
  "face_detection_confidence": 0.5,
  "face_recognition_threshold": 0.6,
  "max_track_age": 30,
  "min_track_hits": 3,
  "face_model": "buffalo_l",
  "detection_model": "yolov8n-face.pt",
  "image_size": 640
}
```

### Configuration Parameters:

- **video_path**: Path to video file or camera index (0 for default webcam)
- **db_path**: Path to SQLite database file
- **skip_frames**: Process every Nth frame (higher = faster but less accurate)
- **log_dir**: Directory for storing logs and images
- **face_detection_confidence**: Minimum confidence for face detection (0.0-1.0)
- **face_recognition_threshold**: Minimum similarity for face matching (0.0-1.0)
- **max_track_age**: Maximum frames to keep track alive without detection
- **min_track_hits**: Minimum detections before confirming a track
- **face_model**: InsightFace model name (buffalo_l, buffalo_s, etc.)
- **detection_model**: YOLOv8 model path
- **image_size**: Input image size for detection

## Usage

### Basic Usage

Run the tracker with default configuration:

```bash
python main.py
```

### Using Custom Configuration

```bash
python main.py path/to/custom_config.json
```

### Controls

- **Press 'q'**: Quit the application
- **Ctrl+C**: Force stop

### Expected Output

When running, you'll see:

```
============================================================
Intelligent Face Tracker - Katomaran Hackathon
============================================================

[1/6] Initializing Database...
[2/6] Initializing Logger...
[3/6] Loading Face Detector (YOLOv8)...
[4/6] Loading Face Recognizer (InsightFace)...
[5/6] Loading Face Tracker (DeepSort)...
[6/6] Loading Known Faces from Database...

✓ System Initialized Successfully!
============================================================

Opening video file: sample_video.mp4
Video FPS: 30, Total Frames: 1500

[ENTRY] Face ID 001 detected at 10:45:03
Total Unique Visitors: 1
[ENTRY] Face ID 002 detected at 10:45:15
Total Unique Visitors: 2
[EXIT] Face ID 001 exited at 10:46:12
[RECOGNITION] Face ID 001 recognized with confidence 0.87
[ENTRY] Face ID 001 detected at 10:47:20
Total Unique Visitors: 2

End of video reached.

============================================================
Session Summary
============================================================
Total Unique Visitors: 2
Today's Visitors: 2
Today's Entries: 3
Today's Exits: 1
============================================================
```

## Module Details

### detection.py
- **Purpose**: Face detection using YOLOv8
- **Key Functions**:
  - `detect_faces()`: Detect faces in frame
  - `crop_face()`: Extract face regions
  - `draw_detections()`: Visualize detections

### recognition.py
- **Purpose**: Face recognition using InsightFace
- **Key Functions**:
  - `get_embedding()`: Generate face embedding
  - `recognize_face()`: Match face against database
  - `add_known_face()`: Register new face

### tracking.py
- **Purpose**: Multi-object tracking using DeepSort
- **Key Functions**:
  - `update()`: Update tracks with new detections
  - `get_new_entries()`: Detect new entries
  - `assign_face_id()`: Link track to face ID

### database.py
- **Purpose**: Data persistence with SQLite
- **Key Functions**:
  - `register_face()`: Store new face
  - `log_event()`: Record entry/exit
  - `get_unique_visitor_count()`: Query statistics

### logger.py
- **Purpose**: Event logging and image storage
- **Key Functions**:
  - `log_entry()`: Log entry event
  - `log_exit()`: Log exit event
  - `save_face_image()`: Store cropped faces

## Database Schema

### faces table
```sql
CREATE TABLE faces (
    face_id INTEGER PRIMARY KEY AUTOINCREMENT,
    embedding BLOB NOT NULL,
    first_seen TIMESTAMP,
    last_seen TIMESTAMP,
    visit_count INTEGER
)
```

### events table
```sql
CREATE TABLE events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    face_id INTEGER,
    event_type TEXT,
    timestamp TIMESTAMP,
    image_path TEXT
)
```

### system_logs table
```sql
CREATE TABLE system_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    log_level TEXT,
    message TEXT,
    timestamp TIMESTAMP
)
```

## Troubleshooting

### Issue: "Could not load YOLOv8 face model"
**Solution**: The system will automatically fall back to standard YOLOv8n. For better face detection, download a face-specific model.

### Issue: "Error loading InsightFace model"
**Solution**: Run `pip install insightface` and ensure models are downloaded. First run will download automatically.

### Issue: "Video file not found"
**Solution**: Check the `video_path` in config.json and ensure the file exists.

### Issue: Low detection accuracy
**Solution**: Adjust `face_detection_confidence` and `face_recognition_threshold` in config.json. Lower values = more detections but more false positives.

### Issue: Slow performance
**Solution**: Increase `skip_frames` value to process fewer frames. Consider using a smaller model or reducing video resolution.

## Performance Tips

1. **Frame Skipping**: Set `skip_frames` to 5-10 for better performance
2. **Model Selection**: Use lighter models (yolov8n) for faster processing
3. **Resolution**: Reduce input video resolution if processing is slow
4. **GPU Support**: Install CUDA-enabled PyTorch for GPU acceleration

## Future Enhancements

- [ ] GPU acceleration for faster processing
- [ ] Web dashboard for live monitoring
- [ ] Multi-camera support
- [ ] Face attribute analysis (age, gender, emotion)
- [ ] Alert system for specific individuals
- [ ] Export reports in multiple formats
- [ ] Cloud storage integration
- [ ] REST API for remote access

## Dependencies

- **ultralytics**: YOLOv8 for face detection
- **insightface**: Face recognition and embeddings
- **deep-sort-realtime**: Object tracking
- **opencv-python**: Video processing and image operations
- **numpy**: Numerical computations
- **pandas**: Data manipulation
- **pillow**: Image processing
- **sqlite3**: Database management (built-in)

## License

This project is open-source and available for educational and commercial use.

## Credits

Developed as part of a technical evaluation task by Katomaran Technologies to demonstrate real-time AI-based face tracking and visitor analytics.

## Support

For issues, questions, or contributions, please visit the project repository or contact the development team.
✅ Verification Checklist (For Reviewers)

To successfully run this project after cloning, please follow these steps:

1.Install dependencies:
pip install -r requirements.txt

2.Run the main file:
python main.py

3.The following files/folders will be auto-created during execution:

visitors.db → stores all face logs

logs/ → saves entry/exit face snapshots

events.log → tracks system events

4.Note:

The virtual environment (venv/) and logs are not included to keep the repository lightweight.

If you see model loading messages or the database being created for the first time, that is expected.

5.Demo video & screenshots:

    Watch demo on Google Drive
-- Screenshots available in the screenshots/ folder.-

This project was developed as part of a technical evaluation task by https://katomaran.com/