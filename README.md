# Football Analytics with Computer Vision

A computer vision pipeline for analyzing football match footage. The system detects and tracks players, referees, and the ball, identifies teams based on player appearance, estimates ball possession, compensates for camera movement, maps player positions to a football-pitch coordinate system, and estimates player speed and distance covered.

## Key Features

- **Object Detection:** Detects players, referees, and the ball using YOLO.
- **Multi-Object Tracking:** Tracks players across video frames with ByteTrack.
- **Team Classification:** Uses K-Means clustering on player appearance to assign players to teams.
- **Ball Possession Analysis:** Associates the ball with nearby players and calculates team possession percentages.
- **Camera Movement Estimation:** Uses optical flow to estimate camera movement between frames.
- **Pitch Coordinate Transformation:** Applies a perspective transformation to map image coordinates to pitch coordinates.
- **Speed and Distance Estimation:** Estimates player speed and accumulated distance covered.
- **Video Visualization:** Produces an annotated video showing tracks, team colors, ball possession, camera movement, speed, and distance.

## Technologies

- Python
- Ultralytics YOLO
- OpenCV
- Supervision (ByteTrack)
- NumPy
- pandas
- scikit-learn
- Pickle (Python standard library)

## Project Structure

```text
.
├── main.py
├── yolo_inference.py
├── trackers/
│   └── tracker.py
├── team_assigner/
│   └── team_assigner.py
├── player_ball_assigner/
│   └── player_ball_assigner.py
├── camera_movement_estimator/
│   └── camera_movement_estimator.py
├── view_transformer/
│   └── view_transformer.py
├── speed_and_distance_estimator/
│   └── speed_and_distance_estimator.py
├── utils/
│   ├── bbox_utils.py
│   └── video_utils.py
├── models/
│   ├── best.pt
│   └── last.pt
├── stubs/
│   ├── track_stubs.pk1
│   └── camera_movement_stub.pk1
├── input_videos/
├── output_videos/
├── runs/
├── development_and_analysis/
└── training_notebooks/
    └── football_training_yolo_v5.ipynb
```

## How It Works

The main pipeline in `main.py` processes the match video through the following stages:

1. **Video Input:** Reads the source video from `input_videos/`.
2. **Detection and Tracking:** YOLO detects the objects of interest, while ByteTrack maintains player identities across frames.
3. **Position Extraction:** Calculates representative positions for tracked players and the ball.
4. **Camera Motion Compensation:** Estimates camera movement using optical flow and adjusts tracked positions.
5. **Pitch Mapping:** Transforms adjusted image positions into pitch coordinates using a perspective transformation.
6. **Ball Position Interpolation:** Fills missing ball positions between detected frames.
7. **Speed and Distance:** Estimates player speed and cumulative distance covered.
8. **Team Assignment:** Clusters player appearance to identify the two teams.
9. **Possession Assignment:** Associates the ball with a player and derives team ball-possession statistics.
10. **Visualization:** Draws tracking annotations and analysis results, then saves the processed video.

## Installation

Clone the repository:

```bash
git clone https://github.com/Zidanselawi/Football-Analytics-Computer-Vision.git
cd Football-Analytics-Computer-Vision
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Place the source match video in the configured input path and ensure the model and tracking stub files are available.

Run the full football analytics pipeline:

```bash
python main.py
```

The processed video is saved to:

```text
output_videos/output_video.avi
```

For standalone YOLO inference on the configured input video:

```bash
python yolo_inference.py
```

## Training

The `training_notebooks/football_training_yolo_v5.ipynb` notebook contains the model training workflow.

## Author

**Zidan Selawi**

GitHub: [@Zidanselawi](https://github.com/Zidanselawi)
