import tensorflow as tf
import numpy as np
from app.utils.preprocessing import ImagePreprocessor
from app.model.cbam import CBAM
from PIL import Image
import os

# Load model
model = tf.keras.models.load_model('models/dr_model.h5', custom_objects={'CBAM': CBAM})
preprocessor = ImagePreprocessor()

# Load a real image
image_path = '../dataset/train_images/000c1434d8d7.png'
if os.path.exists(image_path):
    image = Image.open(image_path).convert('RGB')
    image_array = np.array(image)
    print('Image shape:', image_array.shape)

    processed = preprocessor.preprocess_without_batch(image_array)
    processed = np.expand_dims(processed, axis=0)

    predictions = model.predict(processed, verbose=0)[0]
    print('Predictions:', predictions)
    print('Predicted class:', np.argmax(predictions))
    print('Confidence:', predictions[np.argmax(predictions)])
else:
    print('Image not found')