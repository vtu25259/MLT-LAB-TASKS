# Task 3: Decision Tree using ID3 idea (entropy) via sklearn's DecisionTreeClassifier
# Dataset: Iris

# Run: pip install -U scikit-learn  (if needed)

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def run():
    data = load_iris()
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    clf = DecisionTreeClassifier(criterion="entropy", random_state=42)
    clf.fit(Xtr, ytr)
    preds = clf.predict(Xte)
    print("Test accuracy:", accuracy_score(yte, preds))
    print("\nDecision tree rules:\n")
    print(export_text(clf, feature_names=list(data.feature_names)))
    # Classify a new sample:
    new = [[5.1, 3.5, 1.4, 0.2]]
    print("New sample prediction:", data.target_names[clf.predict(new)[0]])

if __name__ == "__main__":
    run()
