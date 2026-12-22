
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score


X, y = make_classification(
    n_samples=500,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    random_state=42
)

data = {
    "study_hours": X[:, 0],
    "attendance": X[:, 1],
    "pass": y
}

df = pd.DataFrame(data)

x = df[["study_hours", "attendance"]]
y = df["pass"]


x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)


scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = LogisticRegression()
model.fit(x_train, y_train)

y_probability = model.predict_proba(x_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_probability)

auc = roc_auc_score(y_test, y_probability)

print("AUC Score:", auc)


plt.plot(fpr, tpr, label="ROC Curve")
plt.plot([0, 1], [0, 1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Student Pass/Fail Prediction")

plt.legend()
plt.grid()
plt.show()
