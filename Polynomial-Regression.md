## Polynomial Regression
import numpy as np       
import matplotlib.pyplot as plt          
from sklearn.linear_model import LinearRegression            
from sklearn.preprocessing import PolynomialFeatures         
from sklearn.metrics import mean_squared_error         
np.random.seed(0)             
X = 2 * np.random.rand(100, 1)             
y = 5 * X**2 + 3 * X + 1 + np.random.randn(100, 1)            
degree = 2  # Degree of the polynomial            
poly_features = PolynomialFeatures(degree=degree, include_bias=False)             
X_poly = poly_features.fit_transform(X)         
lin_reg = LinearRegression()
lin_reg.fit(X_poly, y)              
X_new = np.linspace(0, 2, 100).reshape(-1, 1)         
X_new_poly = poly_features.transform(X_new)                         
y_pred = lin_reg.predict(X_new_poly)             
plt.scatter(X, y, label='Original Data')
plt.plot(X_new, y_pred, 'r-', label=f'Polynomial Regression (Degree {degree})')                              
plt.xlabel('X')                
plt.ylabel('y')           
plt.legend()            
plt.show()           
print(f'Coefficients: {lin_reg.coef_}')           
print(f'Intercept: {lin_reg.intercept_}')                  
print(f'Mean Squared Error: {mean_squared_error(y, lin_reg.predict(X_poly))}')                 
