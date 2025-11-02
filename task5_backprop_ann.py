# Task 5: Backpropagation Neural Network (MLP) demo using sklearn's MLPClassifier
# Dataset: Digits (small image dataset)
# Run: pip install -U scikit-learn

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

def run():
    digits = load_digits()
    X, y = digits.data, digits.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42)
    mlp.fit(Xtr, ytr)
    preds = mlp.predict(Xte)
    print("MLP accuracy on digits dataset:", accuracy_score(yte, preds))

if __name__ == "__main__":
    run()
