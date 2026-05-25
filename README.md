# CV_CCA_Theory
# Human Activity Classification via Pose Estimation
**Computer Vision — Complex Computing Problem**
> Name: Arekah Taj | Roll No.: 23-AI-21 

---

## What This Does
Detects human poses from a video and classifies each frame as **Standing**, **Squatting**, or **Jumping** in real time using joint angles from a pre-trained pose model.

---

## How It Works
1. **Pose Detection** : MediaPipe Pose Landmarker Lite extracts 33 body keypoints per frame
2. **Smoothing** : A 4-frame moving average filter reduces keypoint jitter
3. **Joint Angles** : Computes Left Knee, Right Knee, Left Hip, and Right Elbow angles each frame
4. **Classification** : Rule-based classifier uses angle thresholds + hip height to label the activity

---

## Files
| File | Description |
|------|-------------|
| `CV_CCP.py` | Main pipeline script |
| `sample_activity.mp4` | Input video (~6.6s gym clip) |
| `output_annotated.mp4` | Output video with skeleton overlay |
| `joint_angles_plot.png` | Joint angle time-series plot |
| `activity_timeline.png` | Predicted vs Ground Truth timeline |
| `per_frame_report.csv` | Per-frame classification results |
| `pose_landmarker_lite.task` | MediaPipe pre-trained model (auto-downloaded) |

---

## Requirements
```bash
pip install opencv-python mediapipe numpy matplotlib
```

## Run
```bash
python CV_CCP.py
```

---

## Results
| Metric | Value |
|--------|-------|
| Total Frames | 374 |
| Correct Frames | 333 |
| **Overall Accuracy** | **89.0%** |

---

## Activities Classified
- 🟢 **Standing** — Both knees > 150°, hip angle > 150°
- 🔵 **Squatting** — Knee average < 130°, hip Y position low
- 🟣 **Jumping** — Hip Y rises (airborne), 18-frame hold cooldown
