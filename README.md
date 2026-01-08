# Logistic Regression from Scratch

Implementation of logistic regression classifier from scratch using only NumPy, trained on MNIST digit classification.

## Overview

This project builds a complete logistic regression pipeline without using ML libraries like scikit-learn. It demonstrates fundamental machine learning concepts including gradient descent, loss functions, and hyperparameter tuning.

## Problem

Binary classification of handwritten digits (1 vs 6) from the MNIST dataset using logistic regression trained with stochastic gradient descent.

## Algorithms Implemented

### Core Components

```python
sigmoid(z)                    # Logistic activation function
CE_loss(X, y, theta)          # Cross-entropy loss computation
train_logistic_regression()   # SGD training loop
accuracy(X, y, theta)         # Model evaluation
```

### Mathematical Foundation

**Logistic Function:**
$$\hat{o} = \frac{1}{1+e^{-\theta^T x}}$$

**Cross-Entropy Loss:**
$$L = -\frac{1}{M}\sum_{i=1}^{M}[y_i\log(\hat{o}_i) + (1-y_i)\log(1-\hat{o}_i)]$$

**Gradient:**
$$\nabla_\theta L = \frac{1}{M}\sum_{i=1}^{M}(\hat{o}_i - y_i)x_i$$

## Experiments

### Learning Rate Analysis

Trained models with different learning rates to understand convergence:

| Learning Rate | Convergence | Final Accuracy |
|--------------|-------------|----------------|
| 0.001 | Slow, stable | ~97% |
| 0.01 | Balanced | ~98% |
| 0.1 | Fast, may oscillate | ~97% |

### Batch Size Analysis

Explored the effect of mini-batch sizes on training:

| Batch Size | Updates/Epoch | Noise Level | Convergence |
|------------|---------------|-------------|-------------|
| 1000 | Few | Low | Smooth but slow |
| 100 | Moderate | Medium | Balanced |
| 10 | Many | High | Fast but noisy |

## Key Findings

1. **Learning rate tradeoff**: Too low = slow convergence, too high = instability
2. **Batch size tradeoff**: Larger batches = smoother gradients but fewer updates
3. **Sweet spot**: lr=0.01 with batch_size=32 provides good balance

## Tech Stack

- **Language**: Python
- **Libraries**: NumPy (core), Matplotlib (visualization), scikit-learn (data loading only)
- **Dataset**: MNIST (via OpenML)

## Project Structure

```
logistic-regression-mnist/
├── logistic_regression_mnist.ipynb  # Full implementation
└── README.md
```

## Results

- **Test Accuracy**: ~98% on 1 vs 6 classification
- **Training Time**: ~6 minutes for 250 epochs

## Skills Demonstrated

- Machine learning fundamentals
- Gradient descent optimization
- Loss function implementation
- Hyperparameter tuning
- Experimental analysis and visualization
- Mathematical derivations (gradient computation)

## Usage

```python
# Initialize and train
theta = np.random.randn(N) * 0.01
trained_theta = train_logistic_regression_model(
    X, y, theta,
    lr=0.01,
    batch_size=32,
    max_epoch=250
)

# Evaluate
test_acc = accuracy(X_test, y_test, trained_theta)
print(f"Test Accuracy: {test_acc:.2f}%")
```
