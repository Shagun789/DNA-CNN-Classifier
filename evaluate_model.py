import numpy as np
import json
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Data load karo (same split jo training ke time use hua tha)
X_data = np.load("data/X_data.npy")
y_data = np.load("data/y_data.npy")

with open("data/label_map.json") as f:
    label_map = json.load(f)

class_names = list(label_map.keys())
X_data = X_data.reshape(-1, 64, 64, 1).astype("float32")

X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
)

# Trained model load karo
model = tf.keras.models.load_model("models/virus_cnn_model.keras")

# Test set par predictions
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Classification report (precision, recall, f1 per class)
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\n=== Confusion Matrix ===")
print(cm)

# Confusion matrix ko image ke roop mein save karo (resume/README ke liye achha visual)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Virus Genome Classification")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("\nSaved confusion_matrix.png")