# NAME: AREKAH 
# ROLL NO. : 23-AI-21
# Computer Vision Complex Computing Problem

# Human Activity Classification via Pose Estimation 
# Video Source : sample_activity.mp4  (local file — trimmed clip)
# Contents     : ~6.6s gym clip 
# Model        : MediaPipe Pose Landmarker Lite (pre-trained)
# Activities   : Standing, Squatting, Jumping  (3 classes)

import cv2, os, urllib.request, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import deque, Counter
warnings.filterwarnings("ignore")

import mediapipe as mp
from mediapipe.tasks.python        import BaseOptions
from mediapipe.tasks.python.vision import (PoseLandmarker,
                                            PoseLandmarkerOptions,
                                            RunningMode,
                                            PoseLandmarksConnections)

VIDEO_PATH = "sample_activity.mp4"
OUT_PATH   = "output_annotated.mp4"
MODEL_PATH = "pose_landmarker_lite.task"

SMOOTH_WIN = 4          # smoothing window (frames)

JUMP_HOLD_FRAMES = 18

if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe model (~5 MB)…")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/latest/"
        "pose_landmarker_lite.task", MODEL_PATH)
    print("Done.")

CONNECTIONS = PoseLandmarksConnections.POSE_LANDMARKS

# TASK 1: Pose Detection & Pre-processing
# ---------------------------------------

# HELPERS
def compute_angle(a, b, c):
    """Angle at joint B formed by A-B-C (degrees)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc  = a - b, c - b
    cos_val = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))

def moving_avg(buf, val):
    """Sliding-window smoothing to reduce keypoint jitter."""
    buf.append(val)
    return float(np.mean(buf))

def draw_skeleton(frame, lm_px, W, H):
    for conn in CONNECTIONS:
        s, e = conn.start, conn.end
        if s < len(lm_px) and e < len(lm_px):
            x1, y1 = int(lm_px[s][0]), int(lm_px[s][1])
            x2, y2 = int(lm_px[e][0]), int(lm_px[e][1])
            if 0<=x1<W and 0<=y1<H and 0<=x2<W and 0<=y2<H:
                cv2.line(frame, (x1,y1), (x2,y2), (0,165,255), 2)
    for (x, y) in lm_px:
        xi, yi = int(x), int(y)
        if 0<=xi<W and 0<=yi<H:
            cv2.circle(frame, (xi,yi), 5, (0,255,0), -1)
            cv2.circle(frame, (xi,yi), 5, (255,255,255), 1)

# GROUND TRUTH  (manually observed, frame-by-frame)
def get_ground_truth(frame_idx):
    fi = frame_idx  # 0-indexed
    # Rep 1
    if   fi <= 13:  return "Standing"   
    elif fi <= 46:  return "Squatting"
    elif fi <= 81:  return "Jumping"  
    elif fi <= 121: return "Squatting"  
    elif fi <= 155: return "Jumping"   
    elif fi <= 187: return "Squatting" 
    elif fi <= 225: return "Jumping"   
    elif fi <= 264: return "Squatting" 
    elif fi <= 295: return "Jumping"   
    elif fi <= 341: return "Squatting" 
    elif fi <= 372: return "Jumping"   
    else:           return "Standing"

# TASK 3: Rule-Based Activity Classification
# ----------------------------------------------

def classify_activity(knee_L, knee_R, hip_angle, hip_y_norm,
                      hip_y_velocity, jump_cooldown):
    """
    Parameters:
    knee_L, knee_R   : smoothed knee angles (degrees)
    hip_angle        : smoothed left hip angle (degrees)
    hip_y_norm       : smoothed hip Y normalised [0,1]; larger = lower
    hip_y_velocity   : Δhip_y_norm per frame (negative = moving up,
                                               positive = moving down)
    jump_cooldown    : frames remaining in jump-hold window (int ≥ 0)

    Returns:
    activity  : str  — one of "Standing", "Squatting", "Jumping"
    new_cooldown : int — updated cooldown to pass on next call
    """
    knee_avg = (knee_L + knee_R) / 2

    # Step 1: Squatting 
    if knee_avg < 130 and hip_y_norm > 0.55:
        return "Squatting", 0

    # Step 2: Jumping  
    still_squatting = (knee_avg < 140) and (hip_y_norm > 0.55)

    jump_triggered = False
    if hip_y_norm < 0.52:                               # (a) airborne
        jump_triggered = True
    if hip_y_velocity < -0.006 and not still_squatting: # (b) launching
        jump_triggered = True

    if jump_triggered:
        return "Jumping", JUMP_HOLD_FRAMES             

    if jump_cooldown > 0:
        return "Jumping", jump_cooldown - 1

    # Step 3: Standing 
    if knee_L > 150 and knee_R > 150 and hip_angle > 150:
        return "Standing", 0

    # Step 4: Squatting (full condition) 
    if knee_avg < 125 and hip_angle < 135:
        return "Squatting", 0

    if hip_y_velocity > 0.002 and knee_avg < 165:
        return "Squatting", 0

    if knee_avg > 160:
        return "Standing", 0
    return "Squatting", 0

# PROCESS VIDEO

cap   = cv2.VideoCapture(VIDEO_PATH)
FPS   = cap.get(cv2.CAP_PROP_FPS)
W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video : {W}×{H} @ {FPS:.1f} fps | {TOTAL} frames | {TOTAL/FPS:.1f} s")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_PATH, fourcc, FPS, (W, H))

buf = {k: deque(maxlen=SMOOTH_WIN) for k in
       ["knee_L", "knee_R", "elbow_R", "hip_L", "hip_y"]}

frame_indices   = []
knee_L_angles   = []
knee_R_angles   = []
elbow_angles    = []
hip_angles      = []
activity_labels = []
ground_truths   = []

prev_hip_y   = None
jump_cooldown = 0   

ACT_COLORS = {
    "Standing":  (0,   220,   0),   # green
    "Squatting": (0,   100, 255),   # orange
    "Jumping":   (180,   0, 255),   # purple
}

options = PoseLandmarkerOptions(
    base_options = BaseOptions(model_asset_path=MODEL_PATH),
    running_mode = RunningMode.VIDEO,
    num_poses    = 1,
    min_pose_detection_confidence = 0.5,
    min_pose_presence_confidence  = 0.5,
    min_tracking_confidence       = 0.5,
)

SAVE_AT = {0, TOTAL//4, TOTAL//2, 3*TOTAL//4, TOTAL-2}

print("\nProcessing…")
with PoseLandmarker.create_from_options(options) as detector:
    fi = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_us    = int((fi / FPS) * 1_000_000)
        result   = detector.detect_for_video(mp_image, ts_us)

        annotated = frame.copy()

        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            lm    = result.pose_landmarks[0]
            lm_px = [(l.x * W, l.y * H) for l in lm]
            lm_n  = [(l.x, l.y) for l in lm]

            L_SHO = lm_px[11]; R_SHO = lm_px[12]
            R_ELB = lm_px[14]; R_WRI = lm_px[16]
            L_HIP = lm_px[23]; R_HIP = lm_px[24]
            L_KNE = lm_px[25]; R_KNE = lm_px[26]
            L_ANK = lm_px[27]; R_ANK = lm_px[28]

            hip_y_n = lm_n[23][1]

            raw_knee_L  = compute_angle(L_HIP, L_KNE, L_ANK)
            raw_knee_R  = compute_angle(R_HIP, R_KNE, R_ANK)
            raw_elbow_R = compute_angle(R_SHO, R_ELB, R_WRI)
            raw_hip_L   = compute_angle(L_SHO, L_HIP, L_KNE)

            s_knee_L = moving_avg(buf["knee_L"],  raw_knee_L)
            s_knee_R = moving_avg(buf["knee_R"],  raw_knee_R)
            s_elbow  = moving_avg(buf["elbow_R"], raw_elbow_R)
            s_hip    = moving_avg(buf["hip_L"],   raw_hip_L)
            s_hip_y  = moving_avg(buf["hip_y"],   hip_y_n)

            hip_y_vel  = (s_hip_y - prev_hip_y) if prev_hip_y is not None else 0.0
            prev_hip_y = s_hip_y

            # Classify (pass and receive updated cooldown)
            activity, jump_cooldown = classify_activity(
                s_knee_L, s_knee_R, s_hip,
                s_hip_y, hip_y_vel, jump_cooldown
            )

            gt = get_ground_truth(fi)

            frame_indices.append(fi)
            knee_L_angles.append(s_knee_L)
            knee_R_angles.append(s_knee_R)
            elbow_angles.append(s_elbow)
            hip_angles.append(s_hip)
            activity_labels.append(activity)
            ground_truths.append(gt)

            draw_skeleton(annotated, lm_px, W, H)

            overlay = annotated.copy()
            cv2.rectangle(overlay, (0, 0), (W, 310), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.45, annotated, 0.55, 0, annotated)

            col  = ACT_COLORS[activity]
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(annotated, f"Predicted : {activity}",          (20,  62), font, 1.4, col,           3)
            cv2.putText(annotated, f"GT        : {gt}",                (20, 108), font, 1.0, (200,200,200), 2)
            cv2.putText(annotated, f"Knee L    : {s_knee_L:.1f} deg",  (20, 152), font, 1.0, (180,255,180), 2)
            cv2.putText(annotated, f"Knee R    : {s_knee_R:.1f} deg",  (20, 197), font, 1.0, (180,255,180), 2)
            cv2.putText(annotated, f"Hip angle : {s_hip:.1f} deg",     (20, 242), font, 1.0, (180,255,180), 2)
            cv2.putText(annotated, f"Hip Y     : {s_hip_y:.3f}",       (20, 287), font, 1.0, (255,200,100), 2)
            cv2.putText(annotated, f"Frame {fi}/{TOTAL}",
                        (20, H - 30), font, 1.2, (255, 255, 0), 3)

            if fi in SAVE_AT:
                cv2.imwrite(f"skeleton_frame_{fi:04d}.jpg", annotated)
        else:
            prev_hip_y = prev_hip_y

        writer.write(annotated)
        if fi % 50 == 0:
            print(f"  Frame {fi}/{TOTAL} …")
        fi += 1

cap.release()
writer.release()
print(f"\nOutput saved → {os.path.abspath(OUT_PATH)}")

# TASK 3 (continued): Accuracy Report
# --------------------------------------

correct  = sum(p == g for p, g in zip(activity_labels, ground_truths))
accuracy = correct / len(activity_labels) * 100

print(f"  Overall Accuracy : {accuracy:.1f}%  ({correct}/{len(activity_labels)} frames)")
print(f"{'-'*52}")

# PER-FRAME REPORT → CSV

csv_path = "per_frame_report.csv"
with open(csv_path, "w") as f:
    f.write("frame,time_s,knee_L,knee_R,hip,elbow,predicted,ground_truth,correct\n")
    for i, fi in enumerate(frame_indices):
        t  = fi / FPS
        p  = activity_labels[i]
        g  = ground_truths[i]
        ok = int(p == g)
        f.write(f"{fi},{t:.3f},{knee_L_angles[i]:.1f},{knee_R_angles[i]:.1f},"
                f"{hip_angles[i]:.1f},{elbow_angles[i]:.1f},{p},{g},{ok}\n")
print(f"\nPer-frame report → {csv_path}")

# TASK 2: Joint Angle Computation & Tracking — Plots
# ----------------------------------------------------

times = np.array(frame_indices) / FPS

transition_times = [times[i] for i in range(1, len(ground_truths))
                    if ground_truths[i] != ground_truths[i-1]]

# Plot 1: Joint angles 
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
fig.suptitle("Joint Angles Over Time", fontsize=13, fontweight="bold")

plot_cfg = [
    (knee_L_angles, "#1565C0", "Left Knee (°)"),
    (knee_R_angles, "#0288D1", "Right Knee (°)"),
    (hip_angles,    "#2E7D32", "Left Hip (°)"),
    (elbow_angles,  "#E65100", "Right Elbow (°)"),
]
for ax, (data, col, label) in zip(axes, plot_cfg):
    ax.plot(times, data, color=col, linewidth=1.5)
    for tt in transition_times:
        ax.axvline(tt, color="red", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.set_ylabel(label, fontsize=9)
    ax.set_ylim(0, 200)
    ax.grid(True, alpha=0.25)

if transition_times:
    axes[0].axvline(transition_times[0], color="red", linewidth=1.2,
                    linestyle="--", alpha=0.7, label="Activity Transition")
    axes[0].legend(fontsize=8, loc="upper right")
axes[-1].set_xlabel("Time (seconds)", fontsize=10)
plt.tight_layout()
plt.savefig("joint_angles_plot.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: joint_angles_plot.png")

# Plot 2: Activity timeline 
ACT_COLORS_NORM = {k: tuple(c/255 for c in v) for k, v in ACT_COLORS.items()}

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 4), sharex=True)
fig.suptitle("Activity Classification - Predicted vs Ground Truth",
             fontweight="bold")

for t, act in zip(times, activity_labels):
    ax1.bar(t, 1, width=1/FPS, color=ACT_COLORS_NORM[act], align="edge", linewidth=0)
ax1.set_title("Predicted", fontsize=9); ax1.set_yticks([])

for t, act in zip(times, ground_truths):
    ax2.bar(t, 1, width=1/FPS, color=ACT_COLORS_NORM[act], align="edge", linewidth=0)
ax2.set_title("Ground Truth", fontsize=9); ax2.set_yticks([])
ax2.set_xlabel("Time (seconds)")

patches = [mpatches.Patch(color=ACT_COLORS_NORM[k], label=k) for k in ACT_COLORS]
ax1.legend(handles=patches, loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig("activity_timeline.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: activity_timeline.png")

# Summary
print("\n\nACTIVITY DISTRIBUTION (Predicted)")
print(f"{'-'*52}")
for act, count in Counter(activity_labels).most_common():
    pct = count / len(activity_labels) * 100
    print(f"  {act:<12}: {count:>4} frames  ({pct:.1f}%)")
print(f"  \n\nOverall Accuracy : {accuracy:.1f}%")
print(f"{'-'*52}")
print(f"\nTransition times (s) : {[round(t, 2) for t in transition_times]}")