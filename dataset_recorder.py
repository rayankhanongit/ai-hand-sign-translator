import cv2
import numpy as np
import os
import mediapipe as mp

# =========================
# MEDIAPIPE SETUP
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# =========================
# DATASET SETTINGS
# =========================
DATA_PATH = "data"

sequence_length = 30

actions = np.array([
    'HELLO',
    'YES',
    'NO',
    'THANKYOU',
    'LIKE_PROJECT',
    'DISLIKE_PROJECT'
])

# =========================
# CREATE DATA FOLDERS
# =========================
for action in actions:
    os.makedirs(os.path.join(DATA_PATH, action), exist_ok=True)

# =========================
# CAMERA START
# =========================
cap = cv2.VideoCapture(0)

sequence = []
recording = False
current_action = "NONE"
sequence_count = 0

print("\n=========== CONTROLS ===========")
print("H = HELLO")
print("Y = YES")
print("N = NO")
print("T = THANKYOU")
print("L = I LIKE THIS PROJECT")
print("D = I DON'T LIKE THIS PROJECT")
print("Q = QUIT")
print("================================\n")

# =========================
# MAIN LOOP
# =========================
while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    keypoints = []

    # =========================
    # HAND LANDMARK EXTRACTION
    # =========================
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])

    else:
        keypoints = [0] * 63

    # =========================
    # RECORDING LOGIC
    # =========================
    if recording:

        sequence.append(keypoints)

        cv2.putText(
            image,
            f"RECORDING: {current_action}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"Frames: {len(sequence)}/{sequence_length}",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        # SAVE SEQUENCE
        if len(sequence) == sequence_length:

            file_path = os.path.join(
                DATA_PATH,
                current_action,
                f"{sequence_count}.npy"
            )

            np.save(file_path, sequence)

            print(f"✅ Saved {current_action} #{sequence_count}")

            sequence = []
            sequence_count += 1
            recording = False

    else:

        cv2.putText(
            image,
            "READY - PRESS KEY",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # =========================
    # DISPLAY WINDOW
    # =========================
    cv2.imshow("Dataset Recorder", image)

    # =========================
    # KEYBOARD CONTROLS
    # =========================
    key = cv2.waitKey(10) & 0xFF

    # HELLO
    if key == ord('h'):
        current_action = 'HELLO'
        recording = True
        sequence = []
        sequence_count = len(os.listdir(os.path.join(DATA_PATH, current_action)))

    # YES
    elif key == ord('y'):
        current_action = 'YES'
        recording = True
        sequence = []
        sequence_count = len(os.listdir(os.path.join(DATA_PATH, current_action)))

    # NO
    elif key == ord('n'):
        current_action = 'NO'
        recording = True
        sequence = []
        sequence_count = len(os.listdir(os.path.join(DATA_PATH, current_action)))

    # THANKYOU
    elif key == ord('t'):
        current_action = 'THANKYOU'
        recording = True
        sequence = []
        sequence_count = len(os.listdir(os.path.join(DATA_PATH, current_action)))

    # I LIKE THIS PROJECT
    elif key == ord('l'):
        current_action = 'LIKE_PROJECT'
        recording = True
        sequence = []
        sequence_count = len(os.listdir(os.path.join(DATA_PATH, current_action)))

    # I DON'T LIKE THIS PROJECT
    elif key == ord('d'):
        current_action = 'DISLIKE_PROJECT'
        recording = True
        sequence = []
        sequence_count = len(os.listdir(os.path.join(DATA_PATH, current_action)))

    # QUIT
    elif key == ord('q'):
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()