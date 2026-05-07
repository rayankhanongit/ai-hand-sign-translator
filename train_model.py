import os
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.optimizers import Adam

# =========================
# DATA PATH
# =========================
DATA_PATH = os.path.join('data')

# =========================
# ACTIONS
# =========================
actions = np.array([
    'HELLO',
    'YES',
    'NO',
    'THANKYOU',
    'LIKE_PROJECT',
    'DISLIKE_PROJECT'
])

# =========================
# SETTINGS
# =========================
sequence_length = 30

label_map = {label:num for num, label in enumerate(actions)}

# =========================
# LOAD DATA
# =========================
sequences = []
labels = []

print("\n========================")
print("LOADING DATASET")
print("========================\n")

for action in actions:

    folder = os.path.join(DATA_PATH, action)

    if not os.path.exists(folder):
        print(f"Folder missing: {action}")
        continue

    files = os.listdir(folder)

    print(f"{action} -> {len(files)} files")

    for file in files:

        path = os.path.join(folder, file)

        try:

            data = np.load(path, allow_pickle=True)

            # =========================
            # SKIP INVALID SHAPES
            # =========================
            if data.shape != (30, 63):

                print(f"Skipped invalid file: {file} -> {data.shape}")
                continue

            sequences.append(data)
            labels.append(label_map[action])

        except Exception as e:

            print(f"Error loading {file}: {e}")

# =========================
# FINAL DATASET
# =========================
X = np.array(sequences)

y = to_categorical(labels).astype(int)

print("\n========================")
print("FINAL DATASET")
print("========================")
print("X shape:", X.shape)
print("y shape:", y.shape)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# TENSORBOARD
# =========================
log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)

# =========================
# BUILD MODEL
# =========================
model = Sequential()

model.add(
    LSTM(
        64,
        return_sequences=True,
        activation='relu',
        input_shape=(30, 63)
    )
)

model.add(Dropout(0.4))

model.add(
    LSTM(
        128,
        return_sequences=True,
        activation='relu'
    )
)

model.add(Dropout(0.4))

model.add(
    LSTM(
        64,
        return_sequences=False,
        activation='relu'
    )
)

model.add(Dropout(0.4))

model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

model.add(Dense(actions.shape[0], activation='softmax'))

# =========================
# COMPILE MODEL
# =========================
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)

# =========================
# MODEL SUMMARY
# =========================
model.summary()

# =========================
# TRAIN MODEL
# =========================
print("\n========================")
print("TRAINING MODEL...")
print("========================\n")

model.fit(
    X_train,
    y_train,
    epochs=300,
    validation_data=(X_test, y_test),
    callbacks=[tb_callback],
    batch_size=16
)

# =========================
# SAVE MODEL
# =========================
model.save('hand_sign_model.h5')

print("\n========================")
print("MODEL TRAINED SUCCESSFULLY")
print("Saved as: hand_sign_model.h5")
print("========================")