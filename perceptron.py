import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron
from load_data import load_data


data = load_data()



X = np.array(data[:, [0,2]])

Y = np.array(data[:, 4])

Y = Y.flatten()


perceptron = Perceptron(max_iter=100, eta0=1, random_state=0)
perceptron.fit(X, Y)
print("Weights vector w:", perceptron.coef_)
print("Bias b:", perceptron.intercept_)



errors = []
temp = Perceptron(max_iter=1, eta0=1, random_state=0, warm_start=True)

for i in range(10):
    temp.fit(X, Y)
    predictions = temp.predict(X)
    mistakes = int((predictions != Y).sum())
    errors.append(mistakes)



print(errors)

plt.plot(range(1, 11), errors)
plt.xlabel('iterations')
plt.ylabel('misclassified') # name the Y-axis : misclassified
plt.title('Perceptron Learning') # put a title to the line graph : "Perceptron Learning"
plt.show() # display the line graph



# ---- same graph drawing way as "load_data"
plt.scatter(np.array(data[:50, 0]), np.array(data[:50, 2]),
            marker='o', label='setosa')
plt.scatter(np.array(data[50:, 0]), np.array(data[50:, 2]),
            marker='x', label='versicolor')




# ---- 6. Calculate the separating line using only 2 weights now ----
w = perceptron.coef_[0]
'''
=> Get the weights the perceptron learned. These define where the line is.
    
    coef_ = coefficients = weights. After training, "w" contains:
                                                                    w = [w0, w1]
                                                                         ↓    ↓
                                                                      sepal  petal
                                                                      weight weight

'''

b = perceptron.intercept_[0]  # Get the bias — the base value that shifts the line up or down.



x_line = np.linspace(4, 7, 100)
'''
 - create 100 x values ranging between 4 and 7 , why between 4 and 7 ? 
            => because sepal length ranges from ~4 to ~7 in our data.
            
    So , These are the x-coordinates of our line.

'''

y_line = -(w[0] * x_line + b) / w[1]

'''
* Calculate the y-coordinates of the decision boundary line.
This comes from the perceptron math.

'''




# plot the graph of Perceptron classification


plt.plot(x_line, y_line, color='red', label='decision boundary')
plt.xlabel('sepal length')
plt.ylabel('petal length')
plt.legend()
plt.title('Perceptron Classification')
plt.show()



