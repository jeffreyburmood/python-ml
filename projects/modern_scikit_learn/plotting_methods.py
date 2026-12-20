import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
import matplotlib.pyplot as plt

df = pd.read_csv('http://bit.ly/MLtrain')
X = df[['Age', 'Sex', 'Embarked']]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1, stratify=y)

gbc = HistGradientBoostingClassifier(categorical_features=['Sex', 'Embarked'])
gbc.fit(X_train, y_train)
y_pred = gbc.predict(X_test)
print('this is the confusion matrix\n', confusion_matrix(y_test, y_pred))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap='Blues')
plt.show()

ConfusionMatrixDisplay.from_estimator(gbc, X_test, y_test, cmap='Blues')
plt.show()

RocCurveDisplay.from_estimator(gbc, X_test, y_test, plot_chance_level=True)
plt.show()

PrecisionRecallDisplay.from_estimator(gbc, X_test, y_test, plot_chance_level=True)
plt.show()

# use cross validation and display the results
print('this is a cross validation score:\n', cross_val_score(gbc, X, y, cv=5, scoring='roc_auc'))

cv_results = cross_validate(gbc, X, y, cv=5, return_estimator=True, return_indices=True)

RocCurveDisplay.from_cv_results(cv_results, X, y, plot_chance_level=True)
plt.show()

PrecisionRecallDisplay.from_cv_results(cv_results, X, y, plot_chance_level=True)
