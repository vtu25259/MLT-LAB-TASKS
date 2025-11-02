# Task 10: PCA for dimensionality reduction on Digits dataset + classification
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def run():
    digits = load_digits()
    X, y = digits.data, digits.target
    pca = PCA(n_components=30, random_state=42)
    Xp = pca.fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(Xp, y, test_size=0.3, random_state=42)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xtr, ytr)
    preds = clf.predict(Xte)
    print("Accuracy using PCA features:", accuracy_score(yte, preds))
    print("Explained variance ratio (first 5):", pca.explained_variance_ratio_[:5])

if __name__ == "__main__":
    run()
