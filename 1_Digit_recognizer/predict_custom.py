import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn import datasets
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# 1. Train the upgraded model on the full digits dataset

import joblib

saved = joblib.load('digit_model.pkl')
mlp = saved['model']
scaler = saved['scaler']

# 2. Load your custom image, convert to grayscale, invert colors, and resize to 8x8
img = Image.open('my_digit.png').convert('L')
img = ImageOps.invert(
    img
)  # Scikit-learn expects white digits on a black background
img = img.resize((8, 8), Image.Resampling.LANCZOS)

# 3. Scale pixel intensities from 0-255 down to 0-16 to match the dataset
img_array = np.array(img, dtype=np.float64)
img_array = (img_array / 255.0) * 16.0

# 4. Flatten, normalize, and predict
img_flat = img_array.reshape(1, -1)
img_scaled = scaler.transform(img_flat)
prediction = mlp.predict(img_scaled)[0]

# 5. Display what the model sees and its guess
plt.imshow(img_array, cmap='binary')
plt.title(f'Model Prediction: {prediction}', fontsize=14)
plt.axis('off')
plt.show()