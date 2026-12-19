""" Histogram based gradiant boosting can now handle missing data """

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

df = pd.read_csv('http://bit.ly/MLtrain')
X = df[['Age', 'Sex', 'Embarked']]
y = df['Survived']

print('X includes missing data for some of the category features:\n', X)

gbc = HistGradientBoostingClassifier(categorical_features=['Sex', 'Embarked'])
gbc.fit(X, y)  # the data can be fitted without errors despite missing data

# the same is true for predictions using input with missing data
df_new = pd.read_csv('http://bit.ly/MLnewdata')
X_new = df_new[['Age', 'Sex', 'Embarked']]
print('prediction is made without error:\n', gbc.predict(X_new))

# the classifier can automatically handle features that are of type Category in the data frame
cols_to_convert = {'Sex': 'category', 'Embarked': 'category'}
X_cat = X.astype(cols_to_convert)
print('the targeted columns are now of type category instead of type string:\n', X_cat)

# now convert the new data feature types
X_new_cat = X_new.astype(cols_to_convert)

gbc_cat = HistGradientBoostingClassifier(categorical_features='from_dtype')
gbc_cat.fit(X_cat, y)
print('the classifier can now automatically treat the category data type as category features:\n', gbc_cat.predict(X_new_cat))

