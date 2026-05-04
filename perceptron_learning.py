import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_data():
    URL_ = 'iris.data'
    data = pd.read_csv(URL_, header=None)
    print(data)

    # mettre les données linearement separable
    data = data[:100]
    data[4] = np.where(data.iloc[:, -1] == 'Iris-setosa', 0, 1)
    data = np.asmatrix(data, dtype='float64')
    return data


def perceptron(data, num_iter):
    features = np.asarray(data[:, :-1])
    labels = np.asarray(data[:, -1])

    # configurer les poids à 0
    w = np.zeros(shape=(1, features.shape[1] + 1))

    misclassified_ = []

    for epoch in range(num_iter):
        misclassified = 0
        for x, label in zip(features, labels):
            x = np.insert(x, 0, 1)
            y = np.dot(w, x.transpose())  # Calculate the prediction.

            target = 1.0 if (y > 0) else 0.0

            delta = (label - target) # delta = error

            if (delta): #check if delta (error) = 0
                misclassified += 1  # count the mistake
                w += (delta * x)    # update the weight

        misclassified_.append(misclassified)

    return (w, misclassified_)


num_iter = 10
data = load_data()
w, misclassified_ = perceptron(data, num_iter)
print(misclassified_)  # print the errors array

# Graph 1: Misclassification over epochs
epochs = np.arange(1, num_iter + 1)  # [1, 2, 3, ..., 10] for the x-axis
plt.plot(epochs, misclassified_)
plt.xlabel('iterations')
plt.ylabel('misclassified')
plt.title('Misclassifications per Epoch')
plt.show()

#  Graph 2: Data points + decision boundary

# Plot setosa as "o" (first 50 rows), using column 0 (sepal length) and column 2 (petal length)
plt.scatter(np.array(data[:50, 0]), np.array(data[:50, 2]),
            marker='o', label='setosa')

# Plot versicolor as "x" (rows 50-100)
plt.scatter(np.array(data[50:, 0]), np.array(data[50:, 2]),
            marker='x', label='versicolor')

#  Calculate the separating line using our custom w

b = w[0, 0]  # bias weight
w_sepal = w[0, 1]  # weight for sepal length
w_petal = w[0, 3]  # weight for petal length

'''
Why index 1 and 3?
    w[1] = sepal length   (column 0 of data)
    w[3] = petal length   (column 2 of data)  ← this is what we plot on Y axis
'''

# Create 100 x values across the range of sepal length in our data
x_line = np.linspace(4, 7, 100)


y_line = -(w_sepal * x_line + b) / w_petal


plt.plot(x_line, y_line, color='red', label='decision boundary')
plt.xlabel('sepal length')
plt.ylabel('petal length')
plt.legend()
plt.title('Perceptron Classification')
plt.show()