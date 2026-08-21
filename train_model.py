import numpy as np
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Step 1: Data load karo
X_data = np.load("data/X_data.npy")
y_data = np.load("data/y_data.npy")

with open("data/label_map.json") as f:
    label_map = json.load(f)

class_names = list(label_map.keys())
print(f"Dataset: {X_data.shape}, Classes: {class_names}")

# Step 2: CNN ke liye reshape karo (channel dimension add karo — grayscale = 1 channel)
X_data = X_data.reshape(-1, 64, 64, 1).astype("float32")

# Step 3: Train/test split (80/20), stratify taaki har class equally split ho
X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Step 4: Data augmentation — CGR images mein ROTATION nahi karte kyunki har corner
# ek specific nucleotide (A/T/G/C) represent karta hai, rotate karne se data corrupt ho jaata hai.
# Sirf halka zoom aur translation rakha hai.
data_augmentation = models.Sequential([
    layers.RandomZoom(0.08),
    layers.RandomTranslation(0.05, 0.05),
])

# Step 5: CNN architecture — GlobalAveragePooling ki jagah Flatten use kar rahe hain
# kyunki CGR images mein POSITION hi important information hai, jo GAP fek deta hai.
# Spatial size ko chhota karne ke liye ek extra conv+pool layer add ki hai.
model = models.Sequential([
    layers.Input(shape=(64, 64, 1)),
    data_augmentation,

    layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),          # 64 -> 32

    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),          # 32 -> 16

    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),          # 16 -> 8

    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),          # 8 -> 4

    layers.Flatten(),                      # 4*4*64 = 1024 (manageable)
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Step 6: Train karo
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=12, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=80,
    batch_size=8,
    callbacks=[early_stop]
)

# Step 7: Save model
model.save("models/virus_cnn_model.keras")
print("\nModel saved to models/virus_cnn_model.keras")

# Step 8: Training curves plot karo
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["accuracy"], label="train")
axes[0].plot(history.history["val_accuracy"], label="val")
axes[0].set_title("Accuracy")
axes[0].legend()

axes[1].plot(history.history["loss"], label="train")
axes[1].plot(history.history["val_loss"], label="val")
axes[1].set_title("Loss")
axes[1].legend()

plt.savefig("training_curves.png")
print("Saved training_curves.png")