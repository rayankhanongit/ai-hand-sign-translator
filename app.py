from flask import Flask, render_template, Response
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# =========================
# FLASK APP
# =========================
app = Flask(__name__)

# =========================
# LOAD MODEL
# =========================
model = load_model("hand_sign_model.h5")

# =========================
# LABELS
# =========================
actions = np.array([
    "HELLO",
    "YES",
    "NO",
    "THANKYOU",
    "IL",
    "DL"
])

# =========================
# SENTENCE MAP
# =========================
sentence_map = {
    "HELLO": "HELLO",
    "YES": "YES",
    "NO": "NO",
    "THANKYOU": "THANK YOU",
    "IL": "I LIKE THIS PROJECT",
    "DL": "I DON'T LIKE THIS PROJECT"
}

# =========================
# MEDIAPIPE SETUP
# =========================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot access webcam")

# =========================
# GLOBAL VARIABLES
# =========================
sequence = []
current_prediction = "Waiting for gesture..."

threshold = 0.8

# =========================
# VIDEO GENERATOR
# =========================
def generate_frames():

    global current_prediction, sequence

    while True:

        success, frame = cap.read()

        if not success:
            continue

        try:

            # Flip frame
            frame = cv2.flip(frame, 1)

            # Convert BGR -> RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process image
            results = hands.process(image)

            # RGB -> BGR
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            keypoints = []

            # =========================
            # HAND DETECTION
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

                res = model.predict(
                    np.expand_dims(sequence, axis=0),
                    verbose=0
                )[0]

                predicted_class = actions[np.argmax(res)]

                confidence = res[np.argmax(res)]

                if confidence > threshold:

                    current_prediction = sentence_map[predicted_class]

            # =========================
            # TEXT BOX
            # =========================
            cv2.rectangle(
                image,
                (0, 0),
                (1280, 80),
                (0, 0, 0),
                -1
            )

            # =========================
            # DISPLAY TEXT
            # =========================
            cv2.putText(
                image,
                current_prediction,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            # =========================
            # ENCODE FRAME
            # =========================
            ret, buffer = cv2.imencode('.jpg', image)

            frame = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                frame +
                b'\r\n'
            )

        except Exception as e:

            print("FRAME ERROR:", e)

            continue

# =========================
# HOME PAGE
# =========================
@app.route('/')
def index():
    return render_template('index.html')

# =========================
# VIDEO FEED
# =========================
@app.route('/video_feed')
def video_feed():

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True, threaded=True)