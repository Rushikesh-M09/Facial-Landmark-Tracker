import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Aliases for MediaPipe Tasks API
BaseOptions = python.BaseOptions
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions
RunningMode = vision.RunningMode

# Path to your MediaPipe face landmarker model
model_path = "face_landmarker.task"

# Create landmarker
landmarker = FaceLandmarker.create_from_options(
    FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_faces=1
    )
)

# Video capture (0 for webcam, or replace with video file)
# cap = cv2.VideoCapture("9558517-uhd_4096_2160_25fps.mp4")
cap = cv2.VideoCapture(0)
fps = cap.get(cv2.CAP_PROP_FPS)
timestamp = 0

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        print("End of video or cannot read frame.")
        break
    
    key = cv2.waitKey(1)
    
    # Resize & convert to RGB
    img = cv2.resize(img, (860, 480))
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)

    # Detect face landmarks
    results = landmarker.detect_for_video(mp_image, timestamp)
    h, w = img.shape[:2]

    if results.face_landmarks:
        for face_landmarks in results.face_landmarks:
            # Draw landmarks
            for lm in face_landmarks:
                x = int(lm.x * w)
                y = int(lm.y * h)
                cv2.circle(img, (x, y), 1, (255, 255, 0), -1)

    # Show video
    cv2.imshow("Face Landmarks", img)

    # Press 'q' to quit
    if key == ord('q'):
        break

    # Update timestamp
    timestamp += int(1000 / fps)

# Cleanup
cap.release()
landmarker.close()
cv2.destroyAllWindows()