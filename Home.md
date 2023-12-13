## Linear Regression:

### Code:

import numpy as np   
import matplotlib.pyplot as plt    
np.random.seed(0)    
X = 2 * np.random.rand(80, 1)   
y = 4 + 3 * X + np.random.randn(80, 1)    
plt.scatter(X, y, label='Data')    
plt.xlabel('X')   
plt.ylabel('y')     
plt.title('Linear Regression Example')    
plt.show()     
from sklearn.model_selection import train_test_split      
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2, random_state=42)     
from sklearn.linear_model import LinearRegression    
model = LinearRegression()    
model.fit(X, y)    
print("Slope (Coefficient):", model.coef_)     
print("Intercept:", model.intercept_)     
plt.scatter(X, y, label='Data')     
plt.plot(X, model.predict(X), color='green', label='Regression Line')    
plt.xlabel('X')    
plt.ylabel('y')    
plt.title('Linear Regression Example')    
plt.legend()    
plt.show()    
