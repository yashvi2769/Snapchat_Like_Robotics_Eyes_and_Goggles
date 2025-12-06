# Import Required Libraries
import cv2
import numpy as np

# Load Haar Cascade Model for Face Detection and Glasses Image
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
glasses = cv2.imread('glasses.png', -1)  # Load Glasses with Transparency

# Start Video Capture
cap = cv2.VideoCapture(0)

# Process Each Frame
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert Frame to Grayscale for Face Detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect Faces in the Frame
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Overlay Glasses on Detected Faces
    for (x, y, w, h) in faces:

        # Robot Eyes : Dynamically calculate position and draw robotic eyes
        left_eye_x = x + w // 4
        left_eye_y = y + h // 4
        right_eye_x = x + 3 * w // 4
        right_eye_y = y + h // 4

        # Draw Robotic Eyes
        cv2.circle(frame, (left_eye_x, left_eye_y), 15, (0, 255, 0), -1)
        cv2.circle(frame, (right_eye_x, right_eye_y), 15, (0, 255, 0), -1)

        # Resize Glasses
        glasses_resized = cv2.resize(glasses, (w, int(glasses.shape[0] * w / glasses.shape[1])))

        y_offset = y + int(h / 4)
        x_offset = x

        # SAFETY: Prevent glasses from going out of frame
        gh, gw = glasses_resized.shape[:2]
        fh, fw = frame.shape[:2]

        for i in range(gh):
            if y_offset + i >= fh:
                break
            for j in range(gw):
                if x_offset + j >= fw:
                    break

                # Skip transparent pixels
                if glasses_resized[i, j][3] != 0:
                    alpha = glasses_resized[i, j][3] / 255.0

                    frame[y_offset + i, x_offset + j] = (
                        (1 - alpha) * frame[y_offset + i, x_offset + j]
                        + alpha * glasses_resized[i, j][:3]
                    )

    # Display the Resulting Frame with robotic eyes and glasses
    cv2.imshow('Robotic Eyes with Glasses Filter', frame)

    # Press 'q' to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release Video Capture and Close Windows
cap.release()
cv2.destroyAllWindows()
