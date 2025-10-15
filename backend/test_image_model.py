from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import numpy as np
import pickle
import os

# Load model and label encoder
img_model = load_model('model/resnet50_classifier.h5')
le = pickle.load(open('model/label_encoder.pkl', 'rb'))

# Test a sample image
dataset_path = "../Dataset"
first_class = os.listdir(dataset_path)[0]
first_image = os.listdir(os.path.join(dataset_path, first_class))[0]
img_path = os.path.join(dataset_path, first_class, first_image)

print("Testing image:", img_path)

# Preprocess image
img = image.load_img(img_path, target_size=(224, 224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)

# Predict
pred = img_model.predict(x)
idx = int(np.argmax(pred, axis=1)[0])
label = le.inverse_transform([idx])[0]

print("Prediction vector:", pred)
print("Predicted class index:", idx)
print("Predicted label:", label)
