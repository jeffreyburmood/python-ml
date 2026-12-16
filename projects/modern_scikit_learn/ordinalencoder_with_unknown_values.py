
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

# OrdonalEncoder will error if it is presented with data that contains a value that was NOT in the training data set.
# now, there is a way to tell OrdinalEncoder how to handle unknown values in an incoming dataset
# this works the same way as it does in OneHotEncoder

oe = OrdinalEncoder(categories=[['S', 'M', 'L', 'XL']])
print('these are categories known to the encoder\n', oe.categories)

ord_train = pd.DataFrame({'Size':['L', 'S', 'XL']})
oe.fit_transform(ord_train)

# now introduce a dataset with unknown values
ord_test_unknown = pd.DataFrame({'Size': ['S', 'XL', 'XXL', 'XXXl']})
# oe.transform(ord_test_unknown)  # this will generate a ValueError for the two unknown categories

# the issue is fixed by informing OrdinalEncoder about how to handle unknwon values
oe_ignore = OrdinalEncoder(categories=[['S', 'M', 'L', 'XL']],
                           handle_unknown='use_encoded_value', unknown_value=4)
oe_ignore.fit_transform(ord_train)
print('now the transformer can handle unknown values in a standard way\n', oe_ignore.transform(ord_test_unknown))
