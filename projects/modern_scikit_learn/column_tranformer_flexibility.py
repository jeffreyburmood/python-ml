
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer

# column_tranformer can now be trained (fit) to a set of training data with a list of columns, but only the
# relevant columns are required to perform the transform on real data. Also, the order of the columns
# is no longer required to match the training data.
df = pd.read_csv('http://bit.ly/MLtrain', nrows=10)
print(df.columns)

ct = make_column_transformer(
    (OneHotEncoder(), ['Embarked']),
    ('passthrough', ['Fare'])
)
print(ct.fit_transform(df))

df_new = pd.read_csv('http://bit.ly/MLnewdata', nrows=10, usecols=['Fare', 'Cabin', 'Embarked'])
print(df_new.columns)

# now perform another transform with only the relevant columns and a different column order in the real data versus
# the training / fit data
print(ct.transform(df_new))



