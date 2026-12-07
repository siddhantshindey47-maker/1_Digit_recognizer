import base64
import io
from flask import Flask, jsonify, render_template, request
import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import center_of_mass, shift

app = Flask(__name__)

saved = joblib.load('digit_model.pkl')
mlp = saved['model']


@app.route('/')
def index():
  return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
  data = request.get_json()
  image_data = data['image'].split(',')[1]
  img_bytes = base64.b64decode(image_data)

  # 1. Convert to grayscale and invert (white ink on black background)
  img = Image.open(io.BytesIO(img_bytes)).convert('L')
  img = ImageOps.invert(img)

  # 2. Crop tightly to the drawn digit and fit inside a 20x20 box (MNIST standard)
  bbox = img.getbbox()
  if bbox:
    img = img.crop(bbox)
    w, h = img.size
    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Paste onto a 28x28 black canvas
    canvas_28 = Image.new('L', (28, 28), 0)
    canvas_28.paste(img, ((28 - new_w) // 2, (28 - new_h) // 2))
    img_array = np.array(canvas_28, dtype=np.float64)

    # Shift so center of mass sits at (13.5, 13.5) just like MNIST
    if img_array.sum() > 0:
      cy, cx = center_of_mass(img_array)
      img_array = shift(
          img_array, [13.5 - cy, 13.5 - cx], mode='constant', cval=0.0
      )
  else:
    img_array = np.zeros((28, 28), dtype=np.float64)

  # 3. Normalize pixel values to 0..1
  img_norm = np.clip(img_array / 255.0, 0.0, 1.0)

  prediction = int(mlp.predict(img_norm.reshape(1, -1))[0])
  probabilities = mlp.predict_proba(img_norm.reshape(1, -1))[0].tolist()

  # Downsample preview to 8x8 just so your existing HTML grid displays cleanly
  preview_8x8 = np.array(
      Image.fromarray((img_norm * 255).astype(np.uint8)).resize(
          (8, 8), Image.Resampling.BILINEAR
      ),
      dtype=np.float64,
  )
  preview_8x8 = (preview_8x8 / 255.0) * 16.0

  return jsonify({
      'prediction': prediction,
      'probabilities': probabilities,
      'grid_8x8': preview_8x8.tolist(),
  })


if __name__ == '__main__':
  app.run(debug=True)