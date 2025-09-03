"""
Interview Problem: Linear Regression with Gradient Descent

ByteDance Interview Question - September 2, 2025

Problem Statement:
X is 100 random numbers, y = 3x + 2 + random noise.
Use linear regression to fit this relationship and find the coefficients using gradient descent.

Functions:
- generate_data_pairs: Given function to generate training data
- fit: My implementation of gradient descent algorithm to learn coefficients

Self-Assessment:
This is a very simple problem, but the use of PyTorch or other libraries was not allowed, and only NumPy was permitted. The approach implemented here is the simplest and most intuitive method. However, during the actual interview, the execution results were not satisfactory, and the reasons remain unclear.
"""

import numpy as np


def generate_data_pairs(n_samples=100):
    """
    Generate data pairs following y = 3x + 2 + noise using numpy
    
    Args:
        n_samples: Number of data points to generate
    
    Returns:
        X: Input features (n_samples,)
        y: Target values with noise (n_samples,)
    """
    np.random.seed(0)
    
    # Generate 100 random numbers for X
    X = np.random.randn(n_samples)
    
    # Generate y = 3x + 2 + random noise
    noise = np.random.randn(n_samples) * 0.1
    y = 3 * X + 2 + noise
    
    return X, y

def fit(X, y, num_epochs=100, n_samples=100):
    """
    Implement gradient descent to find optimal weight and bias
    Uses stochastic gradient descent (SGD) with sample-by-sample updates
    """
    # loss = (y - weight * X - bias) ** 2
    weight, bias = 0, 0
    lr = 1e-4
    for epoch in range(num_epochs):
        for i in range(n_samples):
            sample_x = X[i];    sample_y = y[i]
            grad_weight = -2 * sample_x * (sample_y - weight * sample_x - bias)
            grad_bias = -2 * (sample_y - weight * sample_x - bias)

            weight -= lr * grad_weight
            bias -= lr * grad_bias

    return weight, bias

def main():
    n_samples = 100
    num_epochs = 200
    X, y = generate_data_pairs(n_samples=n_samples)
    weight, bias = fit(X, y, num_epochs=num_epochs, n_samples=n_samples)

    print(f"The weight is {weight}, the bias is {bias}")

if __name__ == "__main__":
    main()