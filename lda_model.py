import numpy as np

class MultiClassLDA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.W = None
        self.centroids = {}

    def fit(self, X, y):
        n_features = X.shape[1]
        labels = np.unique(y)
        overall_mean = np.mean(X, axis=0)
        SW = np.zeros((n_features, n_features))
        SB = np.zeros((n_features, n_features))

        for c in labels:
            X_c = X[y == c]
            mean_c = np.mean(X_c, axis=0)
            SW += (X_c - mean_c).T @ (X_c - mean_c)
            n_c = X_c.shape[0]
            mean_diff = (mean_c - overall_mean).reshape(-1, 1)
            SB += n_c * (mean_diff @ mean_diff.T)

        A = np.linalg.pinv(SW) @ SB
        eigenvalues, eigenvectors = np.linalg.eig(A)
        idx = np.argsort(np.real(eigenvalues))[::-1]
        self.W = np.real(eigenvectors[:, idx][:, :self.n_components])
        
        X_lda = X @ self.W
        for c in labels:
            self.centroids[c] = np.mean(X_lda[y == c], axis=0)

    def predict(self, X):
        X_lda = X @ self.W
        preds = []
        for x in X_lda:
            distances = [np.linalg.norm(x - self.centroids[c]) for c in self.centroids]
            preds.append(list(self.centroids.keys())[np.argmin(distances)])
        return np.array(preds)