## Multivariable Regression
import numpy as np     
import matplotlib.pyplot as plt    
from sklearn.linear_model import LinearRegression     
from sklearn.model_selection import train_test_split      
from sklearn.metrics import mean_squared_error, r2_score           
np.random.seed(0)           
X = 2 * np.random.rand(100, 3)         
y = 4 + 3 * X[:, 0] + 2 * X[:, 1] + 1.5 * X[:, 2] +np.random.randn(100)       
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)        
model = LinearRegression()     
model.fit(X_train, y_train)          
y_pred = model.predict(X_test)        
print("Coefficients:", model.coef_)      
print("Intercept:", model.intercept_)      
mse = mean_squared_error(y_test, y_pred)     
r2 = r2_score(y_test, y_pred)        
print("Mean Squared Error:", mse)         
print("R-squared (Coefficient of Determination):", r2)           
plt.scatter(y_test, y_pred)       
plt.xlabel("Actual Values")          
plt.ylabel("Predicted Values")      
plt.title("Actual vs. Predicted Values")         
plt.show()