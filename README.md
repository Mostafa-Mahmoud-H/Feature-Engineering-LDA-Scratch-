# 🛠️ Algorithmic Intelligence: Feature Selection & LDA from Scratch

## 📌 Project Overview
This project demonstrates a deep dive into the mathematical foundations of Machine Learning. I implemented several **Feature Selection** methods and a **Multi-Class Linear Discriminant Analysis (LDA)** model entirely from scratch using **NumPy**. 

The goal was to identify which statistical selection methods yield the most informative features for classification on the **Wine Dataset**.

## 📊 Experimental Results
After selecting the **Top 6 Features** using each method and evaluating them through our custom LDA model, we achieved the following results:

| Method | Top Features Indices | Accuracy |
| :--- | :--- | :--- |
| **Pearson** | [6, 11, 5, 12, 10, 3] | 0.9444 |
| **Spearman** | [6, 10, 11, 5, 3, 12] | 0.9444 |
| **Gini Index** | [6, 9, 12, 11, 0, 10] | **1.0000** |
| **Information Gain** | [6, 12, 11, 9, 0, 10] | **1.0000** |
| **Chi-Square (χ²)** | [6, 9, 11, 12, 10, 0] | **1.0000** |

### 🔍 Observations:
* **Information-Based Methods:** Gini, InfoGain, and Chi-Square achieved perfect separation (1.0000 Accuracy), proving their effectiveness in capturing non-linear relationships in this dataset.
* **Consistency:** Feature **index 6** was ranked as a top priority across *all* methods, indicating it is the most discriminative feature for the Wine dataset.

## 🚀 Technical Implementation
### 1. Feature Selectors (`feature_selectors.py`)
* **Correlation-Based:** Pearson (Linear) and Spearman (Rank-based).
* **Information-Based:** Gini Index and Information Gain (Entropy-based) using a custom binning strategy for continuous data.
* **Statistical:** Chi-Square test using contingency tables.

### 2. Multi-Class LDA (`lda_model.py`)
* Implemented the optimization of $S_B$ (Between-class scatter) and $S_W$ (Within-class scatter).
* Solved the generalized eigenvalue problem using **Moore-Penrose Pseudo-Inverse** for stability.
* Integrated a Centroid-based classifier for the prediction phase.

## 📁 How to Run
1. Ensure `numpy`, `pandas`, and `scikit-learn` are installed.
2. Place all `.py` files in the same directory.
3. Run the main script:
   ```bash
   python main.py