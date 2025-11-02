# Task 9: K-Nearest Neighbors (KNN) demo on Iris
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def run():
    data = load_iris()
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(Xtr, ytr)
    preds = knn.predict(Xte)
    print("KNN accuracy:", accuracy_score(yte, preds))

if __name__ == "__main__":
    run()
