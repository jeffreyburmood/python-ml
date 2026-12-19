""" dealing with infrequent category counts that can skew the data """
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

census = pd.read_csv('http://bit.ly/censusdataset')
X = census[['occupation']]

print('these are the category counts for X\n', X.value_counts())

ohe = OneHotEncoder(sparse_output=False)
print('there are currently 15 categories\n', ohe.fit_transform(X))
print(ohe.get_feature_names_out())

# but OHE can now aggregate infrequent categories into one category
# there are three different ways to define what is an infrequent categories

# first is to set min_frequency to a integer representing the minimum count of the category
ohe_min = OneHotEncoder(sparse_output=False, min_frequency=5000)
ohe_min.fit_transform(X)
print('approach 1\n', ohe_min.get_feature_names_out())

# second is to set min_frequency to a float that represents the percentage of the total a category must represent
ohe_min_float = OneHotEncoder(sparse_output=False, min_frequency=0.1)
ohe_min_float.fit_transform(X)
print('appraoch 2\n', ohe_min_float.get_feature_names_out())

# third is to explicitly set the max number of categories to use to represent the data
ohe_max = OneHotEncoder(sparse_output=False, max_categories=5)
ohe_max.fit_transform(X)
print('approach 3\n', ohe_max.get_feature_names_out())

# dealing with infrequent AND unknown categories
# this example has Sales as infrequent and Scientist as unknown
X_new = pd.DataFrame({'occupation':[' Adm-clerical', ' Craft-repair', ' Sales', ' Scientist']})
print('only the first three categories\n', ohe_max.transform(X_new[:3])) # pass the first three entries ONLY to the transformer
print('these are considered the infrequent categories\n', ohe_max.infrequent_categories_)

# now pass all four of the categories to the transform including the unknown category
# ohe_max.transform(X_new)

# two ways to fix the unknown category problem - these work for OrdinalEncoder also
# first
ohe_max_ignore = OneHotEncoder(sparse_output=False, max_categories=5, handle_unknown='ignore')
ohe_max_ignore.fit_transform(X)
print('this will handle the unknown category\n', ohe_max_ignore.transform(X_new))

# second handle unknown as infrequent
ohe_max_inf = OneHotEncoder(sparse_output=False, max_categories=5, handle_unknown='infrequent_if_exist')
ohe_max_inf.fit_transform(X)
print('this will handle the unknown category as an infrequent category\n', ohe_max_inf.transform(X_new))


