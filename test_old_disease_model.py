
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

MODEL_PATH = "models/backup/plant_disease_model_old.keras"

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Old model loaded!")
print("Input:", model.input_shape)
print("Output:", model.output_shape)

image_path = input("Enter leaf image path: ").strip().strip('"')

image = Image.open(image_path).convert("RGB")
image = image.resize((256, 256))

array = np.asarray(image, dtype=np.float32)
array = np.expand_dims(array, axis=0)

prediction = model.predict(array, verbose=0)[0]

predicted_index = int(np.argmax(prediction))
confidence = float(prediction[predicted_index]) * 100

print("\nPrediction index:", predicted_index)
print("Confidence:", round(confidence, 2), "%")
