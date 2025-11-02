# Task 4: Naive Bayes classifier (GaussianNB) on Iris dataset
# Run: pip install -U scikit-learn

from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def run():
    data = load_iris()
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = GaussianNB()
    clf.fit(Xtr, ytr)
    preds = clf.predict(Xte)
    print("Accuracy:", accuracy_score(yte, preds))
    print("\nClassification report:\n", classification_report(yte, preds, target_names=data.target_names))

if __name__ == "__main__":
    run()
