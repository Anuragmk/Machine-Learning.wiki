## Linear Regression with Gradient Descent

import numpy as np    
import matplotlib.pyplot as plt   
np.random.seed(0)    
X = 2 * np.random.rand(100, 1)    
y = 4 + 3 * X + np.random.randn(100, 1)      
learning_rate = 0.01    
num_iterations = 1000       
theta0 = np.random.randn()    
theta1 = np.random.randn()    
for i in range(num_iterations):     
y_pred = theta0 + theta1 * X      
error = y_pred - y      
gradient_theta0 = (1/len(X)) * np.sum(error)      
gradient_theta1 = (1/len(X)) * np.sum(error * X)      
theta0 = theta0 - learning_rate * gradient_theta0     
theta1 = theta1 - learning_rate * gradient_theta1       
print("Intercept (theta0):", theta0)     
print("Slope (theta1):", theta1)     
plt.scatter(X, y, label='Data')        
plt.plot(X, theta0 + theta1 * X, color='red', label='Regression Line')          
plt.xlabel('X')          
plt.ylabel('y')          
plt.title('Linear Regression with Gradient Descent')              
plt.legend()     
plt.show()