# Task 7: Logistic Regression demo (classification) on Iris (binary by selecting two classes)
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def run():
    data = load_iris()
    # select only two classes for binary logistic regression (0 and 1)
    mask = data.target != 2
    X = data.data[mask]
    y = data.target[mask]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = LogisticRegression(max_iter=200)
    clf.fit(Xtr, ytr)
    preds = clf.predict(Xte)
    print("Accuracy:", accuracy_score(yte, preds))
    print(classification_report(yte, preds))

if __name__ == "__main__":
    run()
