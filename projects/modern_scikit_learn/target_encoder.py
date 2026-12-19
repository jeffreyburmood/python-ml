""" new encoder that calculates the average of each category as it applies to the target value
    useful for high cardinality features
    - by default, the target eoncoder perfoms a smoothing factor for each category average (encoding)  to prevent overfitting """

import pandas as pd
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

df = pd.read_csv('http://bit.ly/MLtrain')
X = df[['Embarked']]
y = df['Survived']

ohe = OneHotEncoder(sparse_output=False)
print('OneHotEncoder category mappings for 4 categories (one is NAN values:\n', ohe.fit_transform(X)[:10])  # look at the first 10 rows of the data fit

te = TargetEncoder()
print('TargetEncoding provides smoothed average for each feature category:\n', te.fit_transform(X, y)[:10])

print('here are the categories:\n', te.categories_)
print('here are the encodings\n', te.encodings_)

# here's the feature category mean (averages) if calculated directly
print('calculated mean:\n', df.groupby('Embarked', dropna=False)['Survived'].mean())

# the TargetEncoder works better on high cardinality data
census = pd.read_csv('http://bit.ly/censusdataset')
census_X = census[['native-country']]
census_y = census['class']

# using ONE generates 42 columns
census_ohe = OneHotEncoder(sparse_output=False)
print('here is the fit for the ONE\n', census_ohe.fit_transform(census_X))

census_te = TargetEncoder()
print('here is the fit for the Target Encoder:\n', census_te.fit_transform(census_X, census_y))

print('here are the categories that it learned:\n', census_te.categories_)
print('here are the associated encodings:\n', census_te.encodings_)

