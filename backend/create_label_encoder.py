import os
from sklearn.preprocessing import LabelEncoder
import pickle

# Your dataset folder
dataset_path = "../Dataset"  # <- this points to E:\Skin-Disease-Detection-using-AI\Dataset

# Get all class names (folder names)
classes = [folder for folder in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, folder))]
print("Found classes:", classes)

# Create label encoder
le = LabelEncoder()
le.fit(classes)

# Save encoder
os.makedirs("model", exist_ok=True)
pickle.dump(le, open("model/label_encoder.pkl", "wb"))
print("✅ Label encoder saved at 'model/label_encoder.pkl'")
