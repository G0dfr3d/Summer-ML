from week4_classifications.ffnn import FeedForwardNeuralNetwork
from week4_classifications.generate_data import cubic_noise

import numpy as np
import matplotlib.pyplot as plt
import os

directory = os.path.join("week4_classifications", "plots", "classification_plots")
os.makedirs(directory, exist_ok=True)

cube_size = 10
n_classes = 8 
relu_predictions = []
sigmoid_predictions = []
std_dev_list = []
length =500
for i in range(length):
  print(f"running experiment: {i+1} out of {length}")
  std_dev = 0.02*(i+1)
  #random seed generator
  rng = np.random.default_rng()
  train_seed = rng.integers(0,1000)
  test_seed = rng.integers(0,1000)
  #create training data and test data
  X, labels = cubic_noise(n_samples = 800, std_dev = 1, seed= train_seed, cube_size=cube_size)
  X_test, labels_test = cubic_noise(n_samples = 400, std_dev = 1.2 , seed= test_seed, cube_size=cube_size)

  #create models
  relu_ffnn = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons= 50, n_classes=n_classes, weights_std_dev= std_dev, activation = "relu" )
  sigmoid_ffnn = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons= 50, n_classes=n_classes, weights_std_dev= std_dev, activation = "sigmoid" )

  #train models
  relu_ffnn.fit(max_iter=1000)
  sigmoid_ffnn.fit(max_iter=1000)

  #predict using models, the predict method returns the accuracies from the predictions
  pred_relu = relu_ffnn.predict(X_test,labels_test)
  pred_sigmoid = sigmoid_ffnn.predict(X_test,labels_test)

  #add to our lists
  relu_predictions.append(pred_relu)
  sigmoid_predictions.append(pred_sigmoid)
  std_dev_list.append(std_dev)

#convert to arrays
relu_predictions = np.array(relu_predictions)
sigmoid_predictions = np.array(sigmoid_predictions)
std_dev_list = np.array(std_dev_list)

plt.figure()
plt.plot(std_dev_list, relu_predictions, label = "relu", color='red')
plt.plot(std_dev_list, sigmoid_predictions, label = "sigmoid", color='blue')
plt.xlabel('Initialised Weights Standard Deviation')
plt.ylabel('Prediction accuracy')
plt.title('Prediction accuracy vs Initialised Weights Standard Deviation')
plt.legend()
path  = os.path.join(directory, 'prediction_accuracy_vs_weight_init_std_dev.png')
plt.savefig(path)
plt.show()
plt.close()