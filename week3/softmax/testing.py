import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from week3.softmax.tf_softmax import TF_Softmax
from week3.softmax.softmax import Softmax
from week3.generate_data import generate_data
'''
n_sample = 100 
n_features = 8 
n_class = 5
std= 5 


X,T,labels,centres=generate_data(n_samples= n_sample , n_features = n_features, n_classes = n_class, std = 5, seed =4)

X_test,T_test,labels_test,_=generate_data(n_samples= n_sample, n_features = n_features, n_classes = n_class , std = 5, seed = 5, centres = centres)


#My model's Prediction
my_softmax = Softmax(X, T)
my_softmax.fit(max_iter=50)
my_pred_labels = my_softmax.predict(X_test)
my_accuracy=my_softmax.calc_accuracy(true_labels=labels_test,pred_labels= my_pred_labels)
my_softmax.plot_loss()

print(my_accuracy)

#Tensorflow prediction
tf_softmax = TF_Softmax(X,T)
tf_softmax.fit(max_iter=50)
tf_pred_labels = tf_softmax.predict(X_test)
tf_accuracy=tf_softmax.calc_accuracy(true_labels=labels_test,pred_labels= tf_pred_labels)
tf_softmax.plot_loss()
print(tf_accuracy)
'''

X_train = np.array([[1,12,1,1],
                    [0.1,-5,3,9],
                    [9,2,1,0]])

T_train = np.array([[1,0,0,0],
                    [1,0,0,0],
                    [0,0,1,0]])

true_labels = np.array([0,0,2])

my_softmax2 = Softmax(X=X_train,T=T_train)
my_weights=my_softmax2.fit(max_iter=100)
my_pred_labels=my_softmax2.predict(X_train)

tf_softmax2 = TF_Softmax(X=X_train, T=T_train)
tf_weights=tf_softmax2.fit(max_iter=100)
tf_pred_labels=tf_softmax2.predict(X_train)

print(f"""predictions: {tf_pred_labels}, {my_pred_labels}
          weights: {tf_weights}, {my_weights}
          accuracy: {tf_softmax2.calc_accuracy(true_labels=true_labels, pred_labels=tf_pred_labels)}, {my_softmax2.calc_accuracy(true_labels=true_labels, pred_labels=my_pred_labels)}""")

my_softmax2.plot_loss()
tf_softmax2.plot_loss()


'''
np.random.seed(42)  # For reproducibility

# Parameters
n_iterations = 50
n_samples = 100
n_features = 8
n_classes = 5

# Store accuracies (column 0: TF, column 1: Custom Softmax)
accuracies = np.zeros((n_iterations, 2))

for i in range(n_iterations):
    # Generate random data
    X = np.random.randn(n_samples, n_features)  # Random features
    labels = np.random.randint(n_classes, size=n_samples)  # Random labels
    T = np.zeros((n_samples, n_classes))
    T[np.arange(n_samples), labels] = 1  # One-hot encode

    # Train and evaluate TF_Softmax
    tf_model = TF_Softmax(X, T)
    tf_model.fit(max_iter=50)
    tf_pred = tf_model.predict(X)
    tf_acc = tf_model.calc_accuracy(labels, tf_pred)

    # Train and evaluate Custom Softmax
    custom_model = Softmax(X, T)
    custom_model.fit(max_iter=50)
    custom_pred = custom_model.predict(X)
    custom_acc = custom_model.calc_accuracy(labels, custom_pred)

    # Store accuracies
    accuracies[i, 0] = tf_acc
    accuracies[i, 1] = custom_acc

    # Print progress
    print(f"Iteration {i+1:2d}: TF Acc = {tf_acc:.3f} | Custom Acc = {custom_acc:.3f}")

# Print accuracies matrix (first 5 rows for brevity)
print("\nAccuracies Matrix (TF vs Custom):")
print(accuracies[:5])  # Show first 5 rows

# Determine the winner
tf_wins = np.sum(accuracies[:, 0] > accuracies[:, 1])
custom_wins = np.sum(accuracies[:, 1] > accuracies[:, 0])
ties = np.sum(accuracies[:, 0] == accuracies[:, 1])

print("\n--- Results ---")
print(f"TF_Softmax wins: {tf_wins} times")
print(f"Custom Softmax wins: {custom_wins} times")
print(f"Ties: {ties} times")

if tf_wins > custom_wins:
    print("\n>>> TF_Softmax is the overall winner! <<<")
elif custom_wins > tf_wins:
    print("\n>>> Custom Softmax is the overall winner! <<<")
else:
    print("\n>>> It's a tie! <<<") 
'''


#python -m week3.softmax.testing