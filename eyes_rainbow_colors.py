# Import necessary libraries
import cv2
import numpy as np
import random

# Load Haar Cascade Model for Face Detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Start Video Capture
cap = cv2.VideoCapture(0)

# Process Each Frame
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert Frame to Grayscale for Face Detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Overlay Dynamic Colored Eyes on Detected Faces
    for (x, y, w, h) in faces:

        # Generate random dynamic RGB color for eyes
        dynamic_color = (random.randint(0,255), random.randint(0,255), random.randint(0,255))

        # Eye positions
        left_eye_x = x + w // 4
        left_eye_y = y + h // 4
        right_eye_x = x + 3 * w // 4
        right_eye_y = y + h // 4

        # Draw eyes
        cv2.circle(frame, (left_eye_x, left_eye_y), 15, dynamic_color, -1)
        cv2.circle(frame, (right_eye_x, right_eye_y), 15, dynamic_color, -1)

    # Display the resulting frame
    cv2.imshow('Dynamic Robot Eye Color', frame)

    # Press 'q' to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

