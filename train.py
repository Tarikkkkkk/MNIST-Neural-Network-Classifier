import numpy as np
import matplotlib.pyplot as plt
from data import load_mnist
from model import NeuralNetwork

def batch(x, y, b_size):
    samples = x.shape[0]
    idx = np.random.permutation(samples)
    x_idx = x[idx]
    y_idx = y[idx]
    for i in range(0, samples, b_size):
        x_batches = x_idx[i:i+b_size]
        y_batches = y_idx[i:i+b_size]
        yield x_batches, y_batches

def one_hot(labels, classes=10):
    return np.eye(classes)[labels]

x_train, y_train, x_t10k, y_t10k = load_mnist()
y_train_one_hot = one_hot(y_train)

nn = NeuralNetwork(inp=784, hid=[256, 128, 64], out=10, learn_rate=0.01)

b_size = 64
losses=[]

for epoch in range(20):
    loss_of_epoch = 0
    for x_batch, y_batch in batch(x_train, y_train_one_hot, b_size):
        loss = nn.train(x_batch, y_batch)
        loss_of_epoch += loss
    
    avg_loss = loss_of_epoch / (x_train.shape[0] / b_size)
    losses.append(loss_of_epoch)
    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

nn.save_weights("model.pkl")

y_train_predictions = nn.f_prop(x_train)
y_train_classes = np.argmax(y_train_predictions, axis=1)
accuracy = np.mean(y_train_classes == y_train)

print(f"Training accuracy: {accuracy*100:.2f}%")

plt.plot(range(1, 21), losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training loss over epochs')
plt.savefig('training_loss.png')
plt.close()