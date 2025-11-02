# Task 11: Support Vector Machine (SVM) demo on Iris
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def run():
    data = load_iris()
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = SVC(kernel='rbf', gamma='scale')
    clf.fit(Xtr, ytr)
    preds = clf.predict(Xte)
    print("SVM accuracy:", accuracy_score(yte, preds))

if __name__ == "__main__":
    run()
