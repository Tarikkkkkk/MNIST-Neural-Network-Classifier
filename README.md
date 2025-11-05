# MNIST Neural Network Classifier

A fully connected feed-forward neural network to classify handwritten digits from the MNIST dataset.  
This project demonstrates the complete training pipeline — from dataset parsing to model evaluation.

---

## Project Overview

This project implements a multilayer perceptron (MLP) capable of recognizing digits (0–9) from 28×28 grayscale images.  
The entire architecture — forward propagation, backpropagation, and gradient descent optimization — is implemented from first principles for educational clarity.

**Key Features:**
- Modular, extensible `NeuralNetwork` class
- ReLU and Softmax activations
- Mini-batch gradient descent
- He weight initialization
- Cross-entropy loss
- Model saving/loading with Pickle
- Training visualization with Matplotlib

---

## Project Structure

- data.py : Loads and normalizes the MNIST dataset
- model.py : Core NeuralNetwork class
- train.py : Training loop, loss tracking, and accuracy computation
- test.py : Model evaluation on unseen test data
- model.pkl : Trained model
- training_loss.png : Example training loss curve

---

## Model Architecture

Default configuration used in final training:

| Layer | Type | Units | Activation |
|:------|:------|:-------|:------------|
| Input | Dense | 784 | — |
| Hidden 1 | Dense | 256 | ReLU |
| Hidden 2 | Dense | 128 | ReLU |
| Hidden 3 | Dense | 64 | ReLU |
| Output | Dense | 10 | Softmax |

**Loss Function:**  
Categorical Cross-Entropy  

**Optimizer:**  
Vanilla Gradient Descent (learning rate = 0.01)

---

## Training Results

| Metric | Value |
|:--------|:------|
| Epochs | 20 |
| Batch Size | 64 |
| Training Accuracy | **98.49 %** |
| Test Accuracy | **97.18 %** |
| Final Loss | **0.0588** |

### Training Loss Curve
<img src="training_loss.png" width="500"/>

---

## Setup and Usage

### 1️⃣ Prepare the Dataset
Download the MNIST data files from [Yann LeCun’s official site](http://yann.lecun.com/exdb/mnist/) and place them in the project root:
train-images.idx3-ubyte
train-labels.idx1-ubyte
t10k-images.idx3-ubyte
t10k-labels.idx1-ubyte

### 2️⃣ Install Dependencies
```bash
pip install numpy matplotlib
```

### 3️⃣ Train the Model
This will:
- Load and preprocess MNIST data
- Train the neural network
- Plot the loss curve
- Save the trained weights to model.pkl

### 4️⃣ Evaluate the Model

Loads the trained weights and reports final test accuracy.

Example Output:
1. Epoch 1, Loss: 0.6962
2. Epoch 10, Loss: 0.1108
3. Epoch 20, Loss: 0.0588
- Training accuracy: 98.49%
- Test accuracy: 97.18%