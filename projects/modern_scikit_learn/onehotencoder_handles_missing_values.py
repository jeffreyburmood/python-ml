
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

df = pd.DataFrame({'letter':['A', 'B', 'C', 'B', np.nan]})
print('single column df with missing valuve\n', df)

ohe = OneHotEncoder(sparse_output=False)

# this used to error if there were any missing values, required a pipeline with an imputer to provide missing values
# now it treats the missing value as a category and attempts to compensate
print('fitted values\n', ohe.fit_transform(df))

print(ohe.categories_)
