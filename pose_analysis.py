import cv2
from ultralytics import YOLO
import numpy as np
import pandas as pd
import os

# Load YOLOv8-pose model
model = YOLO('yolov8n-pose.pt')

def calculate_angle(a, b, c):
    """Calculates the angle between three points (a, b, c) where b is the vertex."""
    a = np.array(a)  # First
    b = np.array(b)  # Mid
    c = np.array(c)  # End
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360-angle
        
    return angle

def process_video(input_path, output_path, csv_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {input_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    data_list = []

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLOv8-pose inference
        results = model(frame, verbose=False)

        # Process results
        if results and len(results[0].keypoints) > 0:
            # Get keypoints for the first person detected
            kpts = results[0].keypoints.data[0].cpu().numpy() # [17, 3] (x, y, conf)
            
            # Keypoint indices for COCO:
            # L-Shoulder: 5, R-Shoulder: 6
            # L-Elbow: 7, R-Elbow: 8
            # L-Wrist: 9, R-Wrist: 10
            # L-Hip: 11, R-Hip: 12
            # L-Knee: 13, R-Knee: 14
            # L-Ankle: 15, R-Ankle: 16
            
            # We'll use the left side as the default "lead" side for side-on
            # But we can also check confidence to decide which side is more visible
            side = "left"
            if kpts[6][2] > kpts[5][2]: # More confident in right shoulder
                l_s, l_e, l_w = 6, 8, 10
                h_h, k_k, a_a = 12, 14, 16
                s_h_k = (6, 12, 14)
                side = "right"
            else:
                l_s, l_e, l_w = 5, 7, 9
                h_h, k_k, a_a = 11, 13, 15
                s_h_k = (5, 11, 13)

            # Calculate metrics
            elbow_angle = calculate_angle(kpts[l_s][:2], kpts[l_e][:2], kpts[l_w][:2])
            knee_angle = calculate_angle(kpts[h_h][:2], kpts[k_k][:2], kpts[a_a][:2])
            hip_flexion = calculate_angle(kpts[s_h_k[0]][:2], kpts[s_h_k[1]][:2], kpts[s_h_k[2]][:2])

            # Store data
            frame_data = {
                'frame': frame_count,
                'detected_side': side,
                'elbow_angle': elbow_angle,
                'knee_angle': knee_angle,
                'hip_flexion': hip_flexion
            }
            # Store all 17 keypoints
            for i in range(17):
                frame_data[f'kp_{i}_x'] = kpts[i][0]
                frame_data[f'kp_{i}_y'] = kpts[i][1]
                frame_data[f'kp_{i}_conf'] = kpts[i][2]
            
            data_list.append(frame_data)

            # Draw skeleton and metrics
            annotated_frame = results[0].plot()
            
            cv2.putText(annotated_frame, f"Knee: {int(knee_angle)}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Elbow: {int(elbow_angle)}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Hip Flex: {int(hip_flexion)}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Visible: {side}", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            
            out.write(annotated_frame)
        else:
            out.write(frame)

        frame_count += 1

    cap.release()
    out.release()
    
    # Save CSV
    df = pd.DataFrame(data_list)
    df.to_csv(csv_path, index=False)
    print(f"Analysis complete. Video saved to {output_path}, Keypoints saved to {csv_path}")

if __name__ == "__main__":
    input_video = "SampleSideonSideBatting.mov"
    output_video = "output_analysis.mp4"
    output_csv = "keypoints_data.csv"
    
    if os.path.exists(input_video):
        process_video(input_video, output_video, output_csv)
    else:
        print(f"Input video {input_video} not found!")
