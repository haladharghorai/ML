
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier , plot_tree
from sklearn.metrics import accuracy_score
data = load_iris()
X=data.data
y=data.target
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)
depths = [2, 3, 5]
accuracies = [] 
for depth in depths:
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)
    print(f"Depth: {depth}, Accuracy: {accuracy:.4f}")

    plt.figure(figsize=(14, 8))

    plot_tree(
        model,
        feature_names=data.feature_names,
        class_names=data.target_names,
        filled=True,
        rounded=True,
        fontsize=9
    )

    plt.title(f"Decision Tree (Max Depth = {depth})")
    plt.show()

plt.figure(figsize=(8,5))
plt.plot(depths, accuracies, marker="o", color="b", linestyle="-", linewidth=2)

plt.title("Model Accuracy vs. Decision Tree Depth")
plt.xlabel("Max Depth")
plt.ylabel("Accuracy Score")
plt.grid(True, linestyle="--", alpha=0.6)

plt.show()