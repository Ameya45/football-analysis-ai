# football-analysis-ai
# ⚽ Football Analysis AI

An end-to-end AI/ML powered football match analysis system that automatically detects and tracks players, assigns teams, measures speed & distance, and calculates ball possession — all from raw broadcast footage.

> **Mini Project | T.E Sem VI | Smt. Indira Gandhi College Of Engineering**

---

## 🎬 Demo



*Input video → AI processed output with player tracking, team assignment, speed stats and possession bar*

---

## 🚀 Features

- 🎯 **Player & Ball Detection** — YOLOv8 custom trained model detects players, referees and ball in every frame
- 🔄 **Multi-Object Tracking** — ByteTrack assigns consistent IDs to players across frames
- 👕 **Automatic Team Assignment** — KMeans clustering separates players into teams based on jersey colors
- ⚽ **Ball Possession Tracking** — Calculates and displays live possession % for each team
- 📷 **Camera Movement Compensation** — Lucas-Kanade Optical Flow detects and adjusts for camera panning
- 📐 **Perspective Transformation** — Maps pixel positions to real world pitch coordinates in meters
- 🏃 **Speed & Distance Estimation** — Calculates each player's speed (km/h) and distance covered (m)

---

## 🛠️ Tech Stack

| Technology | Usage |
|---|---|
| YOLOv8 | Object Detection |
| ByteTrack | Multi-Object Tracking |
| KMeans Clustering | Team Assignment |
| Optical Flow (Lucas-Kanade) | Camera Movement Estimation |
| Perspective Transform | Real World Position Mapping |
| OpenCV | Video Processing & Annotations |
| Python | Core Language |

---

## 📁 Project Structure
```
football-analysis-ai/
├── main.py                          # Main pipeline entry point
├── trackers/
│   └── tracker.py                   # YOLOv8 + ByteTrack tracking
├── team_assigner/
│   └── team_assigner.py             # KMeans team color assignment
├── player_ball_assigner/
│   └── player_ball_assigner.py      # Ball possession assignment
├── camera_movement_estimator/
│   └── camera_movement_estimator.py # Optical flow camera compensation
├── view_transformer/
│   └── view_transformer.py          # Perspective transformation
├── speed_and_distance_estimator/
│   └── speed_and_distance_estimator.py # Speed & distance calculation
└── utils/
    └── video_utils.py               # Video read/write utilities
```

---

## ⚙️ Installation

**1. Clone the repository:**
```bash
git clone https://github.com/Ameya45/football-analysis-ai.git
cd football-analysis-ai
```

**2. Install dependencies:**
```bash
pip install ultralytics supervision opencv-python scikit-learn numpy
```

**3. Add your files:**
- Place your football video in `input_vidoes/`
- Place your trained YOLO model (`best.pt`) in `models/`

**4. Run:**
```bash
python main.py
```

Output video will be saved in `output_videos/`

---

## 🧠 AI/ML Pipeline
```
Raw Video
    ↓
YOLOv8 Detection (players, referees, ball)
    ↓
ByteTrack Multi-Object Tracking
    ↓
KMeans Team Assignment
    ↓
Optical Flow Camera Compensation
    ↓
Perspective Transformation
    ↓
Speed & Distance Estimation
    ↓
Annotated Output Video
```

---

## 📊 Output Overlays

- **Colored ellipses** under each player (color = team)
- **Triangle indicator** on ball and player with possession
- **Live possession bar** at top of frame
- **Speed & distance badge** under each player
- **Camera movement indicator** at bottom of frame

---

## 👨‍💻 Developer

**Ameya Kailas Bhalerao**
T.E Sem VI | Smt. Indira Gandhi College Of Engineering

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/ameya-bhalerao-a34256287/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/Ameya45)

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Roboflow](https://roboflow.com) — Football player detection dataset
- [Supervision](https://github.com/roboflow/supervision) — ByteTrack implementation
