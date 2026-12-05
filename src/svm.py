import numpy as np
from sklearn.metrics import precision_score, f1_score, recall_score
from tqdm import tqdm

class SVM:
    def __init__(self, C: float = 1.0, epochs: int = 100, learning_rate: float = 0.01):
        self.w = None
        self.b = 0.0

        self.C = C
        self.epochs = epochs
        self.learning_rate = learning_rate

        self.losses = []

    def fit(self, X: np.array, y: np.array):
        N, d = X.shape
        self.w = np.zeros((d, ))
        self.b = 0.0
        self.losses = []

        for epoch in tqdm(range(self.epochs)):
            for i in range(N):
                x_i = X[i]
                a_i = y[i]
                # forward
                f_i = x_i @ self.w + self.b

                #backward
                delta_w = None
                delta_b = None
                if (a_i*f_i >= 1):
                    delta_w = self.w / N
                    delta_b = 0.0
                else:
                    delta_w = self.w / N - self.C * a_i * x_i
                    delta_b = self.C * (-a_i)

                self.w = self.w - self.learning_rate*delta_w
                self.b = self.b - self.learning_rate*delta_b

            scores = X @ self.w + self.b
            loss = self.loss_fn(y, scores)
            self.losses.append(loss)
        return self


    def evaluate(self, X: np.array, y_true: np.array):
        y_predict = self.predict(X)

        P = precision_score(y_true, y_predict)
        R = recall_score(y_true, y_predict)
        F1 = f1_score(y_true, y_predict)

        return {
            "Precision": P,
            "Recall": R,
            "F1 score": F1
        }

    def loss_fn(self, y_true: np.ndarray, scores: np.ndarray):
        hinge = np.maximum(0, 1 - y_true * scores).sum()
        return 0.5 * (self.w @ self.w) + self.C * hinge
    

    def predict(self, X: np.ndarray):
        return np.where(X @ self.w + self.b >= 0, 1, -1)