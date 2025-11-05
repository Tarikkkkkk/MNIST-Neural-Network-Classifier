import numpy as np
from data import load_mnist
from model import NeuralNetwork

def one_hot_encode(labels, num_classes=10):
    return np.eye(num_classes)[labels]


_, _, X_test, y_test = load_mnist()
y_test_one_hot = one_hot_encode(y_test)

model = NeuralNetwork(inp=784, hid=[256, 128, 64], out=10, learn_rate=0.01)
model.load_weights("model.pkl")

y_test_pred = model.f_prop(X_test)
y_test_pred_classes = np.argmax(y_test_pred, axis=1)
test_accuracy = np.mean(y_test_pred_classes == y_test)

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")