import gzip
import os
import struct
import urllib.request
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier


# 1. Download official MNIST 28x28 files directly (bypasses OpenML parser bug)
def load_mnist():
  base_url = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
  files = {
      'train_img': 'train-images-idx3-ubyte.gz',
      'train_lbl': 'train-labels-idx1-ubyte.gz',
      'test_img': 't10k-images-idx3-ubyte.gz',
      'test_lbl': 't10k-labels-idx1-ubyte.gz',
  }
  for fname in files.values():
    if not os.path.exists(fname):
      print(f'Downloading {fname}...')
      urllib.request.urlretrieve(base_url + fname, fname)

  def read_images(path):
    with gzip.open(path, 'rb') as f:
      _, num, rows, cols = struct.unpack('>IIII', f.read(16))
      return np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)

  def read_labels(path):
    with gzip.open(path, 'rb') as f:
      _, num = struct.unpack('>II', f.read(8))
      return np.frombuffer(f.read(), dtype=np.uint8)

  return (
      read_images(files['train_img']) / 255.0,
      read_labels(files['train_lbl']),
      read_images(files['test_img']) / 255.0,
      read_labels(files['test_lbl']),
  )


x_train, y_train, x_test, y_test = load_mnist()

# 2. Train MLP neural network on 60,000 28x28 images
print('Training MLP neural network on 60,000 images...')
mlp = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation='relu',
    solver='adam',
    max_iter=20,
    random_state=42,
    verbose=True,
)
mlp.fit(x_train, y_train)

predictions = mlp.predict(x_test)
print(f'\nMNIST Test Accuracy: {accuracy_score(y_test, predictions):.2%}')

# 3. Save model
joblib.dump({'model': mlp}, 'digit_model.pkl')
print('Saved 28x28 model to digit_model.pkl!')