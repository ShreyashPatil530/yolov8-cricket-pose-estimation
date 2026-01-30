# Cricket Biomechanics - Pose Estimation & Keypoint Analysis

## Approach
This project implements a pose-based movement analysis pipeline for cricket batting technique. Given the requirements for stability and sports-specific metrics, I chose the **YOLOv8-Pose** model (Ultralytics) for its robustness in detecting person keypoints even with complex movements and varying camera angles.

### Model Used & Why
- **Model:** YOLOv8n-Pose (Nano version)
- **Why:** 
    - **Speed:** Capable of real-time processing which is essential for phone-recorded video analysis.
    - **Robustness:** Handles occlusions and fast movements (like a cricket bat swing) better than many other pre-trained models.
    - **Precision:** Provides 17 COCO-style keypoints with high confidence scores, allowing for accurate joint angle calculations.
    - **Comparison:** I initially considered MediaPipe, but YOLOv8-Pose offered more consistent detections for this specific "side-on" use case where limbs might overlap significantly.

## Metrics Defined
I focus on three key biomechanical metrics for a cricket shot:

1.  **Lead Knee Angle:** 
    - **What:** Angle between Hip, Knee, and Ankle of the front leg.
    - **Importance:** A stable power base in cricket comes from the lead knee flex. Too much or too little bend can affect balance and shot power.
2.  **Lead Elbow Angle:** 
    - **What:** Angle between Shoulder, Elbow, and Wrist of the top hand.
    - **Importance:** "Elbow up" is a fundamental coaching cue for straight-bat shots. Tracking this ensures the batsman isn't "chicken-winging" or losing control.
3.  **Hip Flexion (Posture):** 
    - **What:** Angle between Shoulder, Hip, and Knee.
    - **Importance:** Measures the bend at the waist. Maintaining a stable posture during the stride and impact is crucial for head stability and alignment.

## Model Improvement Thinking

### 1. Observed Problems
- **Jitter:** While YOLO is robust, frame-to-frame keypoint coordinates sometimes "vibrate" slightly, which can lead to spikey angle data.
- **Occlusion:** When the bat or the body itself blocks a limb (e.g., front leg blocking back leg), the model might guess or misplace keypoints.
- **Side-On Ambiguity:** In some frames, distinguishing between the "left" and "right" side of the body can be tricky if the player is perfectly side-on.

### 2. Proposed Improvements
- **Accuracy:** Implement a **Kalman Filter** or a temporal smoothing function (like a Moving Average or Savitzky-Golay filter) to reduce jitter.
- **Sport Adaptation:** Fine-tune the model on a **Cricket Pose Dataset** (like the Cricket-Pose dataset or custom-labeled frames of batsmen/bowlers). Standard COCO models aren't trained on the specific "crouched" or "lunging" poses of cricket.
- **3D Pose Estimation:** Use a model that predicts 3D coordinates (Z-axis) to capture depth information, which is vital for analyzing "opening up" or "falling over" movements.

### 3. Data Collection
- Collect 5,000 - 10,000 frames of cricket batting and bowling from multiple angles (side-on, front-on, 45-degree).
- Label them with high precision, specifically marking keypoints that are often occluded (like the hidden hip or shoulder).
- Include diverse lighting conditions (stadium floodlights vs. natural daylight) and different jersey colors.

### 4. Data Split
- **Train (70%):** To learn the variety of cricket poses.
- **Validation (15%):** For hyperparameter tuning and preventing overfitting.
- **Test (15%):** Held-out set to evaluate performance on unseen players and environments.

### 5. Evaluation Metrics
- **PCK (Percentage of Correct Keypoints):** To measure if predicted points are within a certain distance of ground truth.
- **MPJPE (Mean Per Joint Position Error):** For 3D pose accuracy.
- **Angle Error:** Comparing calculated joint angles against expert manual annotations.

## Output Files
- `output_analysis.mp4`: Video with skeleton overlay and real-time metric Display.
- `keypoints_data.csv`: Frame-wise keypoint coordinates and calculated metrics.
# yolov8-cricket-pose-estimation
