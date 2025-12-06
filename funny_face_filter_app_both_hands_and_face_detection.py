# Import necessary libraries
import cv2
import numpy as np

# Load models
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
hand_cascade = cv2.CascadeClassifier('hand_haarcascade.xml')  # Requires a hand cascade file

# Load glasses PNG
glasses = cv2.imread('glasses.png', -1)

# Start video capture
cap = cv2.VideoCapture(0)

# Process Each Frame
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert Frame to Grayscale for Detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces and hands
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    hands = hand_cascade.detectMultiScale(gray, 1.1, 4)

    # Apply filters to faces
    for (x, y, w, h) in faces:
        
        # Robot eyes
        left_eye_x = x + w // 4
        left_eye_y = y + h // 4
        right_eye_x = x + 3 * w // 4
        right_eye_y = y + h // 4

        # Draw robotic eyes
        cv2.circle(frame, (left_eye_x, left_eye_y), 15, (0,255,0), -1)
        cv2.circle(frame, (right_eye_x, right_eye_y), 15, (0,255,0), -1)

        # Glasses overlay
        glasses_resized = cv2.resize(glasses, (w, int(glasses.shape[0] * w / glasses.shape[1])))
        gh, gw = glasses_resized.shape[:2]

        # Calculate offsets for glasses overlay
        y_offset = y + h // 4
        x_offset = x

        # Overlay glasses with transparency
        for i in range(gh):
            for j in range(gw):
                if y_offset + i >= frame.shape[0] or x_offset + j >= frame.shape[1]:
                    continue
                if glasses_resized[i, j][3] != 0:
                    alpha = glasses_resized[i, j][3] / 255.0
                    frame[y_offset + i, x_offset + j] = (
                        (1 - alpha) * frame[y_offset + i, x_offset + j] + alpha * glasses_resized[i, j][:3]
                    )

    # Highlight detected hands
    for (hx, hy, hw, hh) in hands:
        cv2.rectangle(frame, (hx, hy), (hx + hw, hy + hh), (255, 0, 0), 2)
        cv2.putText(frame, 'Hand', (hx, hy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

    # Display the resulting frame
    cv2.imshow('Funny Face + Object Filter', frame)

    # Press 'q' to Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()