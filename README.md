# Credit Card Fraud Detection using RBF Classifier 💳

## Overview
This project focuses on detecting fraudulent credit card transactions using an **RBF (Radial Basis Function) classifier**.
The model is designed to be **interpretable and computationally efficient**, addressing the limitations of linear models and black-box deep learning approaches in fraud detection systems.

Gaussian centers are initialized using **K-Means clustering**, enabling better representation of complex transaction patterns.

---

## Motivation
Fraud detection datasets are:
- Highly imbalanced
- Non-linearly separable
- Sensitive to false negatives

This project demonstrates how **RBF-based models can achieve strong fraud recall while maintaining transparency and low computational cost**, making them suitable for real-world financial systems.

---

## Dataset
- Credit card transaction dataset
- Features include anonymized transaction attributes
- Highly imbalanced fraud vs non-fraud classes

*(Dataset source can be added here if applicable)*

---

## Methodology
1. Data preprocessing and normalization
2. Class imbalance handling techniques
3. K-Means clustering for RBF center initialization
4. RBF-based classification
5. Threshold tuning for recall optimization
6. ROC-AUC based evaluation

---

## Model Highlights
- Non-linear decision boundaries
- Interpretable Gaussian basis functions
- Faster training compared to deep models
- Robust fraud recall performance

---

## Evaluation Metrics
- ROC-AUC
- Precision, Recall, F1-score
- Confusion Matrix
- Fraud Recall (primary focus)

---

## Results
- Improved detection of fraudulent transactions
- Lower false negatives compared to linear classifiers
- Efficient inference suitable for large-scale deployment

---

## Technologies Used
- Python
- Scikit-learn
- NumPy, Pandas
- Matplotlib, Seaborn

---

## Future Improvements
- Adaptive center selection
- Hybrid RBF + ensemble models
- Cost-sensitive learning
- Real-time fraud detection pipeline

---
