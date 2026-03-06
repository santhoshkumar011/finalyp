import tensorflow as tf
import numpy as np
from app.utils.preprocessing import ImagePreprocessor
from app.model.cbam import CBAM

# Load model
model = tf.keras.models.load_model('models/dr_model.h5', custom_objects={'CBAM': CBAM})
preprocessor = ImagePreprocessor()

# Create a dummy image
dummy_image = np.random.rand(224, 224, 3).astype(np.float32)
processed = preprocessor.preprocess_without_batch(dummy_image)
processed = np.expand_dims(processed, axis=0)

# Predict
predictions = model.predict(processed, verbose=0)[0]
print('Predictions:', predictions)
print('Predicted class:', np.argmax(predictions))
print('Confidence:', predictions[np.argmax(predictions)])