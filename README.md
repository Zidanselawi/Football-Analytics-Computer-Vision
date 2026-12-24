# Advanced Football Match Analysis & Player Performance Tracking

A computer vision system for analyzing football match footage. The pipeline detects and tracks players, referees, and the ball, identifies teams from player appearance, estimates ball possession, compensates for camera movement, maps player positions to pitch coordinates, and estimates player speed and distance covered.

## Key Features

- **Object Detection:** Detects players, referees, and the ball using YOLO.
- **Multi-Object Tracking:** Maintains player identities across frames with ByteTrack.
- **Team Classification:** Uses K-Means clustering on player appearance to assign players to teams.
- **Ball Possession Analysis:** Associates the ball with nearby players and calculates team possession percentages.
- **Camera Movement Compensation:** Estimates camera movement using optical flow and adjusts tracked positions.
- **Pitch Coordinate Transformation:** Maps image positions to a football-pitch coordinate system using perspective transformation.
- **Speed and Distance Estimation:** Estimates player speed and accumulated distance.
- **Ball Position Interpolation:** Interpolates missing ball detections between frames.
- **Video Visualization:** Generates an annotated video with tracking IDs, team colors, possession, camera movement, speed, and distance.

## Technology Stack

- Python
- Ultralytics YOLO
- OpenCV
- Supervision (ByteTrack)
- NumPy
- pandas
- scikit-learn
- Pickle (Python standard library)

## Repository Structure

```text
Football-Analytics-Computer-Vision/
├── main.py
├── yolo_inference.py
├── requirements.txt
├── .gitattributes
├── .gitignore
├── camera_movement_estimator/
│   └── camera_movement_estimator.py
├── development_and_analysis/
│   └── color_assignment.ipynb
├── input_videos/
│   └── 08fd33_4.mp4
├── models/
│   ├── best.pt
│   └── last.pt
├── output_videos/
│   ├── cropped_img.jpg
│   └── output_video.avi
├── player_ball_assigner/
│   └── player_ball_assigner.py
├── runs/
│   └── detect/
├── speed_and_distance_estimator/
│   └── speed_and_distance_estimator.py
├── stubs/
│   ├── camera_movement_stub.pk1
│   └── track_stubs.pk1
├── team_assigner/
│   └── team_assigner.py
├── trackers/
│   └── tracker.py
├── training_notebooks/
│   └── football_training_yolo_v5.ipynb
├── utils/
│   ├── bbox_utils.py
│   └── video_utils.py
├── view_transformer/
│   └── view_transformer.py
└── yolov8x.pt
```

## How It Works

The main pipeline in `main.py` processes the configured match video through these stages:

1. **Video Input:** Reads `input_videos/08fd33_4.mp4`.
2. **Detection and Tracking:** YOLO detects objects of interest and ByteTrack maintains player identities across frames.
3. **Position Extraction:** Calculates representative positions for tracked players and the ball.
4. **Camera Motion Compensation:** Estimates camera movement using optical flow and adjusts tracked positions.
5. **Pitch Mapping:** Applies a perspective transformation to map adjusted image positions into pitch coordinates.
6. **Ball Position Interpolation:** Fills missing ball positions between detections.
7. **Speed and Distance:** Estimates player speed and cumulative distance covered.
8. **Team Assignment:** Uses player appearance clustering to assign players to two teams.
9. **Possession Assignment:** Associates the ball with a player and derives team possession statistics.
10. **Visualization:** Draws tracking and analysis annotations and saves the processed video.

## Installation

Model weights and video assets are managed with Git LFS.

1. Install [Git LFS](https://git-lfs.com/).
2. Initialize Git LFS:

   ```bash
   git lfs install
   ```

3. Clone the repository:

   ```bash
   git clone https://github.com/Zidanselawi/Football-Analytics-Computer-Vision.git
   cd Football-Analytics-Computer-Vision
   ```

4. Create and activate a virtual environment:

   **Windows (PowerShell):**

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run commands from the repository root so that the configured relative paths resolve correctly.

### Full Football Analytics Pipeline

```bash
python main.py
```

The pipeline reads `input_videos/08fd33_4.mp4`, uses the model at `models/best.pt`, and loads the tracking and camera-movement data from the corresponding files in `stubs/`. The annotated output is saved to:

```text
output_videos/output_video.avi
```

### Standalone YOLO Inference

```bash
python yolo_inference.py
```

This script runs the YOLO model on the configured input video and prints detection results for the first frame. Ultralytics saves prediction output under its `runs/detect/` output directory.

## Main Components

- **`main.py`** — orchestrates the complete football analytics workflow.
- **`trackers/tracker.py`** — object detection, ByteTrack tracking, ball interpolation, and track annotation.
- **`team_assigner/team_assigner.py`** — player appearance clustering and team assignment.
- **`player_ball_assigner/player_ball_assigner.py`** — assigns ball possession to players.
- **`camera_movement_estimator/`** — estimates camera movement with optical flow and adjusts player positions.
- **`view_transformer/`** — maps image coordinates to pitch coordinates.
- **`speed_and_distance_estimator/`** — estimates and visualizes player speed and distance.
- **`utils/`** — video input/output and bounding-box geometry helpers.
- **`stubs/`** — serialized tracking and camera-movement data used by the main pipeline.

## Training and Development

- `training_notebooks/football_training_yolo_v5.ipynb` contains the YOLOv5 training workflow.
- `development_and_analysis/color_assignment.ipynb` contains experiments related to player color and team assignment.

## Author

**Zidan Selawi**

[GitHub Profile](https://github.com/Zidanselawi)
