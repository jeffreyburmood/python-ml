
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

df = pd.read_csv('http://bit.ly/MLtrain', nrows=10)
X = df[['Embarked', 'Age']]
y = df['Survived']

one = OneHotEncoder()
imp = SimpleImputer()
ct = make_column_transformer(
    (one, ['Embarked']),
    (imp, ['Age'])
)

logreg = LogisticRegression()
pipe = make_pipeline(ct, logreg)
print(pipe.fit(X, y))

# now find the imputed valve for Age used in training the model
# previously you had to do this:
print(pipe.named_steps['columntransformer'].named_transformers_['simpleimputer'].statistics_)

# now you can do can subscript into the column transformer inside the pipeline
print(pipe['columntransformer']['simpleimputer'].statistics_)
