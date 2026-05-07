import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================
model = load_model('hand_sign_model.h5')

# =========================
# LABELS
# =========================
actions = np.array([
    'HELLO',
    'YES',
    'NO',
    'THANKYOU',
    'I LIKE THIS PROJECT',
    "I DON'T LIKE THIS PROJECT"
])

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
# VIDEO CAPTURE
# =========================
cap = cv2.VideoCapture(0)

sequence = []
sentence = []

threshold = 0.8

# =========================
# MAIN LOOP
# =========================
while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # Convert color
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hands
    results = hands.process(image)

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    keypoints = []

    # =========================
    # DETECT HAND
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
    # BUILD SEQUENCE
    # =========================
    sequence.append(keypoints)

    sequence = sequence[-30:]

    # =========================
    # PREDICTION
    # =========================
    if len(sequence) == 30:

        res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]

        predicted_class = actions[np.argmax(res)]

        confidence = res[np.argmax(res)]

        # Confidence threshold
        if confidence > threshold:

            if len(sentence) == 0:
                sentence.append(predicted_class)

            elif predicted_class != sentence[-1]:
                sentence.append(predicted_class)

        # Keep only latest sentence
        if len(sentence) > 5:
            sentence = sentence[-5:]

        # Display prediction
        cv2.rectangle(image, (0, 0), (640, 60), (0, 0, 0), -1)

        cv2.putText(
            image,
            f"{predicted_class} ({confidence:.2f})",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    # =========================
    # SHOW WINDOW
    # =========================
    cv2.imshow("Live Hand Sign Translator", image)

    # Quit
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()