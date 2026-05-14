import numpy as np
import pandas as pd

class PearsonFeatureSelector:
    def corr(self, x, y):
        x_mean, y_mean = np.mean(x), np.mean(y)
        num = np.sum((x - x_mean) * (y - y_mean))
        den = np.sqrt(np.sum((x - x_mean)**2) * np.sum((y - y_mean)**2))
        return abs(num / den) if den != 0 else 0
        
    def fit(self, X, y):
        return np.array([self.corr(X[:, i], y) for i in range(X.shape[1])])

class SpearmanFeatureSelector:
    def rank_data(self, x):
        temp = x.argsort()
        ranks = np.empty_like(temp)
        ranks[temp] = np.arange(len(x))
        return ranks + 1
    
    def spearman_corr(self, x, y):
        rx, ry = self.rank_data(x), self.rank_data(y)
        n = len(rx)
        d_squared_sum = np.sum((rx - ry)**2)
        return 1 - (6 * d_squared_sum) / (n * (n**2 - 1))
        
    def fit(self, X, y):
        return np.array([abs(self.spearman_corr(X[:, i], y)) for i in range(X.shape[1])])

class GiniIndexSelector:
    def gini(self, y):
        _, counts = np.unique(y, return_counts=True)
        prob = counts / len(y)
        return 1 - np.sum(prob**2)
    
    def fit(self, X, y):
        scores = []
        for i in range(X.shape[1]):
            feature = X[:, i]
            bins = np.linspace(np.min(feature), np.max(feature), 11)
            binned = np.digitize(feature, bins)
            weighted_gini = 0
            for v in np.unique(binned):
                subset_y = y[binned == v]
                weighted_gini += (len(subset_y)/len(y)) * self.gini(subset_y)
            scores.append(weighted_gini)
        return np.array(scores)

class InformationGainSelector:
    def entropy(self, y):
        _, counts = np.unique(y, return_counts=True)
        prob = counts / len(y)
        return -np.sum(prob * np.log2(prob + 1e-9))
    
    def fit(self, X, y):
        parent_ent = self.entropy(y)
        scores = []
        for i in range(X.shape[1]):
            feature = X[:, i]
            bins = np.linspace(np.min(feature), np.max(feature), 11)
            binned = np.digitize(feature, bins)
            weighted_ent = sum((len(y[binned==v])/len(y)) * self.entropy(y[binned==v]) for v in np.unique(binned))
            scores.append(parent_ent - weighted_ent)
        return np.array(scores)

class ChiSquareSelector:
    def fit(self, X, y):
        scores = []
        for i in range(X.shape[1]):
            bins = np.linspace(np.min(X[:, i]), np.max(X[:, i]), 6)
            f_cat = np.digitize(X[:, i], bins)
            obs = pd.crosstab(f_cat, y).values
            row_s, col_s = obs.sum(axis=1).reshape(-1, 1), obs.sum(axis=0).reshape(1, -1)
            exp = (row_s @ col_s) / obs.sum()
            scores.append(np.sum((obs - exp)**2 / (exp + 1e-9)))
        return np.array(scores)