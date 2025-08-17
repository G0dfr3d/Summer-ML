import pandas as pd
from week4_classifications.ffnn import FeedForwardNeuralNetwork
from week4_classifications.ffnn2 import FeedForwardNeuralNetwork2 # doesnt do any validation
from week4_classifications.generate_data import cubic_noise
import os
import numpy as np 
path = os.path.join("week4_classifications", "plots", "classification_plots", "activations_avg_accuracies")
os.makedirs(path, exist_ok=True)

# Create data
cube_size = 3
experiments = 100
results = []

for exp in range(experiments):
  print(f"running experiment: {exp+1}")

  rng = np.random.default_rng()
  train_seed = int(rng.integers(0, 10000))
  test_seed  = int(rng.integers(0, 10000))
  X,labels = cubic_noise(n_samples = 800, std_dev = 0.5, seed = train_seed, cube_size =  cube_size) #Nose ensures each time a differnt noise is generated

  # Create models
  ffnn_relu = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons=100, n_classes=8, weights_std_dev=0.1,activation = 'relu')
  ffnn_sigmoid = FeedForwardNeuralNetwork(input_data=X, labels=labels, n_hidden_neurons=100, n_classes=8, weights_std_dev=0.1, activation = "sigmoid")

  #train models
  relu_fit = ffnn_relu.fit(learning_rate=0.01, max_iter=1000)
  sigmoid_fit = ffnn_sigmoid.fit(learning_rate=0.01, max_iter=1000)

  # Now generate test data 
  X_test, labels_test = cubic_noise(n_samples=400, std_dev=0.4, seed = test_seed, cube_size = cube_size)
  #compare the predictions between the models 

  relu_pred = ffnn_relu.predict(X = X_test, labels = labels_test)
  simgoid_pred = ffnn_sigmoid.predict(X = X_test, labels = labels_test)

  results.append({'Experiment' : exp+1,
                  'ReLU_Val_Test_Diff' : relu_fit,
                  'Sigmoid_Val_Test_Diff' : sigmoid_fit,
                  'ReLU_Prediction_Accuracy': relu_pred,
                  'Sigmoid_Prediction_Accuracy': simgoid_pred
                  })
  
#convert results to datafram and save as csv
df = pd.DataFrame(results)
df.to_csv(os.path.join(path,"activations_validation_tests_and_prediction_accuracies.csv"))

print("All experiments completed. ")

experiments2 = 30 
max_iterations = [200,500,1000]
results2 = []

for i in range(len(max_iterations)):
  for exp in range(experiments2):
    print(f"running experiment: {exp+1}")
    rng = np.random.default_rng()
    train_seed2 = int(rng.integers(0, 10000))
    test_seed2  = int(rng.integers(0, 10000))

    X2,labels2 = cubic_noise(n_samples = 400, std_dev = 0.5, seed = train_seed2, cube_size =  cube_size)
    
    ffnn2_relu = FeedForwardNeuralNetwork2(input_data=X2, labels=labels2, n_hidden_neurons=100, n_classes=8, weights_std_dev=0.1,activation = 'relu')
    ffnn2_sigmoid = FeedForwardNeuralNetwork2(input_data=X2, labels=labels2, n_hidden_neurons=100, n_classes=8, weights_std_dev=0.1, activation = "sigmoid")

    relu_fit2= ffnn2_relu.fit(max_iter=max_iterations[i])
    sigmoid_fit2 = ffnn2_sigmoid.fit(max_iter=max_iterations[i])

    X_test2, labels_test2 = cubic_noise(n_samples=400, std_dev=0.4, seed = test_seed2, cube_size = cube_size)

    relu_pred2 = ffnn2_relu.predict(X=X_test2, labels= labels_test2)
    sigmoid_pred2 = ffnn2_sigmoid.predict(X=X_test2, labels= labels_test2)

    results2.append({
      'Experiment' : exp+1,
      'max_iter': max_iterations[i],
      'ReLU Test Accuracy' : relu_pred2,
      'Sigmoid Test Accuracy' : sigmoid_pred2,
    })

df2 = pd.DataFrame(results2)
df2.to_csv(os.path.join(path,"activations_accuracy_by_max_iterations.csv"))