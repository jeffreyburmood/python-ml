import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn import set_config

df = pd.read_csv('http://bit.ly/MLtrain', nrows=10)
X = df[['Embarked', 'Fare', 'Sex', 'Parch']]
y = df['Survived']

# By default, all transformers return numpy arrays or sparse arrays
# for example, the following OneHotEncoder transformer will return a sparse array
ohe_sparse_array = OneHotEncoder()
print('this is a default sparse array:\n', ohe_sparse_array.fit_transform(X[['Embarked', 'Sex']]))

# now output a dense numpy array
ohe_numpy_array = OneHotEncoder(sparse_output=False)
print('this is a dense numpy array:\n', ohe_numpy_array.fit_transform(X[['Embarked', 'Sex']]))

# now output a pandas df - this configuration can be set per transformer or for ALL transformers
ohe_pandas_df = OneHotEncoder(sparse_output=False).set_output(transform='pandas')
print('this is a pandas dataframe for just this transformer:\n', ohe_pandas_df.fit_transform(X[['Embarked', 'Sex']]))

# set the pandas df output globally
set_config(transform_output='pandas')

ct_global = make_column_transformer(
    (ohe_numpy_array, ['Embarked']),
    ('passthrough', ['Parch', 'Fare']),
    verbose_feature_names_out=False
)
print('this is a global padnas dataframe:\n', ct_global.fit_transform(X))