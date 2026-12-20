import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay, \
    confusion_matrix_at_thresholds
import matplotlib.pyplot as plt

df = pd.read_csv('http://bit.ly/MLtrain')
X = df[['Age', 'Sex', 'Embarked']]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1, stratify=y)

gbc = HistGradientBoostingClassifier(categorical_features=['Sex', 'Embarked'])
gbc.fit(X_train, y_train)
y_pred = gbc.predict(X_test)
y_score = gbc.predict_proba(X_test)[:, 1]
print('this is the confusion matrix\n', confusion_matrix(y_test, y_pred))
print('this is the confusion matrix with threshold\n', confusion_matrix(y_test, y_score > 0.5))
print('this is the confusion matrix with threshold\n', confusion_matrix(y_test, y_score > 0.2))

tns, fps, fns, tps, thresholds = confusion_matrix_at_thresholds(y_test, y_score)

plt.figure(figsize=(10, 6))
plt.plot(thresholds, tps, label='True Positives')
plt.plot(thresholds, tns, label='True Negatives')
plt.plot(thresholds, fps, label='False Positives')
plt.plot(thresholds, fns, label='False Negatives')
plt.xlabel('Threshold')
plt.ylabel('Count')
plt.title('Confusion Matrix At Classification Thresholds')
plt.legend(loc='upper left')
plt.xticks(np.arange(0, 1.1, 0.1))
plt.grid()
plt.show()
