""" the ability to handle missing values automatically within explicit imputation is now provided in:
    - Decision Tree Classifier
    - Random Forest Classifier
    - Extra Trees Classifier """

import pandas as pd
from sklearn.tree  import DecisionTreeClassifier

df = pd.read_csv('http://bit.ly/MLtrain')
X = df[['Age', 'Fare']]
y = df['Survived']

print('X is missing data\n', X)

dtc = DecisionTreeClassifier()
print('the fit function handles missing data in the input \n', dtc.fit(X, y))

# now load some new data to run through the predictor
df_new = pd.read_csv('http://bit.ly/MLnewdata')
X_new = df_new[['Age', 'Fare']]

print('the new data is missing valves:\n', X_new)
print('the prediction can handle missing data:\n', dtc.predict(X_new))

