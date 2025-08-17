# !!!! remove the hash in line 181 in file ffnn
import pandas as pd
from week4_classifications.ffnn2 import FeedForwardNeuralNetwork2
from week4_classifications.generate_data import cubic_noise
import matplotlib.pyplot as plt
import os
import numpy as np 

path = os.path.join("week4_classifications", "plots", "classification_plots")
os.makedirs(path, exist_ok=True)

# Create data
cube_size = 3

relu_accuracy = []
sigmoid_accuracy = []
num_iteration = []
for i in range(300): 
  print(f"experiment: {i}/300")
  max_iter=50*(i+1)

  #generate random seeds
  rng = np.random.default_rng()
  train_seed = int(rng.integers(0,2000))
  test_seed = int(rng.integers(0,2000))

  #create data and feed into models
  X, labels = cubic_noise(n_samples=1000, std_dev=0.5, seed= train_seed, cube_size=cube_size)
  ffnn_relu = FeedForwardNeuralNetwork2(input_data=X, labels=labels, weights_std_dev=0.1, n_hidden_neurons=20, n_classes=8,activation="relu")
  ffnn_sigmoid = FeedForwardNeuralNetwork2(input_data=X, labels=labels, weights_std_dev=0.1, n_hidden_neurons=20, n_classes=8, activation="sigmoid")

  #train data
  relu_fit = ffnn_relu.fit(max_iter=max_iter)
  sigmoid_fit= ffnn_sigmoid.fit(max_iter=max_iter)

  #create test data
  X_test, labels_test = cubic_noise(n_samples=400, std_dev=0.45, seed= test_seed, cube_size=cube_size)
  relu_pred = ffnn_relu.predict(X=X_test, labels=labels_test)
  sigmoid_pred = ffnn_sigmoid.predict(X=X_test, labels=labels_test)

  relu_accuracy.append(relu_pred)
  sigmoid_accuracy.append(sigmoid_pred)
  num_iteration.append(max_iter)


relu_accuracy = np.array(relu_accuracy)
sigmoid_accuracy = np.array(sigmoid_accuracy)
num_iteration = np.array(num_iteration)

plt.plot(num_iteration, relu_accuracy, label='relu', color="red")
plt.plot(num_iteration, sigmoid_accuracy, label='sigmoid', color="blue")
plt.xlabel("maximum iterations")
plt.ylabel("Prediction Accuracy")
plt.legend()
plt.title("Accuracy vs max_iterations between ReLU and Sigmoid activation functions")
plt.savefig(os.path.join(path, "activation_predictions_vs_max_iterations.png"))
plt.show()










'''
python -m week4_classifications.iterations_test
'''

