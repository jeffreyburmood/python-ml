import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest, chi2

df = pd.read_csv('http://bit.ly/MLtrain', nrows=10)
X = df[['Embarked', 'Sex', 'Parch', 'Fare']]
y = df['Survived']

ohe = OneHotEncoder()
ohe.fit_transform(X[['Embarked', 'Sex']])

# added a get_feature_names_out() method to see the names of the features used during the encoding
print(ohe.get_feature_names_out())

# the get_feature_names_out() method works on a column transform too
ct = make_column_transformer(
    (OneHotEncoder(), ['Embarked', 'Sex']),
    ('passthrough', ['Parch', 'Fare'])
)
print(ct.fit_transform(X))
print(ct.get_feature_names_out())

# you can make the feature names less verbose
ct_concise = make_column_transformer(
    (ohe, ['Embarked', 'Sex']),
    ('passthrough', ['Parch', 'Fare']),
    verbose_feature_names_out=False
)
ct_concise.fit_transform(X)
print(f'these are the less verbose names:\n', ct_concise.get_feature_names_out())

# you can do this with a pipeline too
logreg = LogisticRegression()
pipe = make_pipeline(ct_concise, logreg)
pipe.fit(X, y)
# now print the feature names from the first step of the pipeline
print('these are the feature names from the first step of the pipeline\n', pipe[0].get_feature_names_out())

# here's a pipeline that uses a feature selections transformer and we can see which features are selected to be used
selection = SelectKBest(chi2, k=4)
fs_pipe = make_pipeline(ct_concise, selection, logreg)
fs_pipe.fit(X, y)
print('list the feature names used in the first 2 steps of the pipeline/n', fs_pipe[0:2].get_feature_names_out())

