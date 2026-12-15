
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.compose import make_column_transformer

df = pd.read_csv('http://bit.ly/MLtrain', nrows=10)
X = df[['Embarked', 'Fare', 'SibSp', 'Parch']]

ohe = OneHotEncoder()

# create a transformer to round the Fare valve p to the nearest integer
# match the output feature name to the input feature name
fare_ceiling = FunctionTransformer(np.ceil, feature_names_out='one-to-one')

# now add the SibSp value and the Parch valuve into one feature
def sum_cols(df):
    return np.array(df).sum(axis=1).reshape(-1, 1)

def total_feature_names(transformer, input_features):
    return ['_'.join(['sum', *input_features])]

total = FunctionTransformer(sum_cols, feature_names_out=total_feature_names)

# now build the column transformer
ct = make_column_transformer(
    (ohe, ['Embarked']),
    (fare_ceiling, ['Fare']),
    (total, ['SibSp', 'Parch']),
    verbose_feature_names_out=False
)
print(ct.fit_transform(X))

print('here are the feature names used in the column transformer\n', ct.get_feature_names_out())
