from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Import custom classes from local files
# Ensure feature_selectors.py and lda_model.py are in the same directory
from feature_selectors import (
    PearsonFeatureSelector, 
    SpearmanFeatureSelector, 
    GiniIndexSelector, 
    InformationGainSelector, 
    ChiSquareSelector
)
from lda_model import MultiClassLDA

# Load the Wine dataset (13 features, 3 classes)
data = load_wine()
X, y = data.data, data.target

# Initialize the different feature selection methods
selectors = {
    "Pearson": PearsonFeatureSelector(),
    "Spearman": SpearmanFeatureSelector(),
    "Gini": GiniIndexSelector(),
    "InfoGain": InformationGainSelector(),
    "Chi2": ChiSquareSelector()
}

# Number of top features to select (as per assignment requirements)
k = 6 

print(f"{'Method':<12} | {'Top Features Indices':<25} | {'Accuracy':<10}")
print("-" * 65)

for name, selector in selectors.items():
    # Calculate feature scores
    scores = selector.fit(X, y)
    
    # Sorting logic: 
    # For Gini, lower is better. For others, higher scores are better.
    if name == "Gini":
        indices = np.argsort(scores)[:k]
    else:
        indices = np.argsort(scores)[::-1][:k]
        
    # Reduce dataset to the selected top-k features
    X_selected = X[:, indices]
    
    # Split the reduced data (70% Train, 30% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.3, random_state=42
    )
    
    # Initialize and train the custom LDA model
    # Projecting down to 2 components for multi-class classification
    lda = MultiClassLDA(n_components=2)
    lda.fit(X_train, y_train)
    
    # Make predictions on the test set
    preds = lda.predict(X_test)
    
    # Calculate and display results
    acc = accuracy_score(y_test, preds)
    print(f"{name:<12} | {str(indices):<25} | {acc:.4f}")