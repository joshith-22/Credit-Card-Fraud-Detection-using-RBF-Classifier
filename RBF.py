import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ======================
# STEP 1: LOAD DATA
# ======================
data = pd.read_csv("creditcard_2023.csv")  # your dataset file

# Drop the ID column (not a feature)
if 'id' in data.columns:
    data = data.drop('id', axis=1)

# ======================
# STEP 2: PREPROCESSING
# ======================
X = data.drop('Class', axis=1)
y = data['Class']

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Balance dataset safely (1:5 ratio)
fraud = data[data['Class'] == 1]
non_fraud = data[data['Class'] == 0]

# Avoid sampling errors
sample_size = min(len(non_fraud), len(fraud) * 5)
non_fraud_sampled = non_fraud.sample(sample_size, random_state=42)

balanced_data = pd.concat([fraud, non_fraud_sampled]).sample(frac=1, random_state=42)


X_bal = scaler.fit_transform(balanced_data.drop('Class', axis=1))
y_bal = balanced_data['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_bal, y_bal, test_size=0.2, random_state=42)

# ======================
# STEP 3: RBF NETWORK
# ======================
class RBFNet:
    def __init__(self, num_centers=10, sigma=None):
        self.num_centers = num_centers
        self.sigma = sigma

    def _kernel(self, center, data_point):
        return np.exp(-np.linalg.norm(center - data_point) ** 2 / (2 * self.sigma ** 2))

    def _calculate_interpolation_matrix(self, X):
        G = np.zeros((X.shape[0], self.num_centers))
        for i, x in enumerate(X):
            for j, c in enumerate(self.centers):
                G[i, j] = self._kernel(c, x)
        return G

    def fit(self, X, y):
        # Choose centers using K-Means
        kmeans = KMeans(n_clusters=self.num_centers, random_state=42).fit(X)
        self.centers = kmeans.cluster_centers_

        # Compute sigma (spread)
        if self.sigma is None:
            d_max = np.max([np.linalg.norm(c1 - c2) for c1 in self.centers for c2 in self.centers])
            self.sigma = d_max / np.sqrt(2 * self.num_centers)

        # Compute interpolation matrix G
        G = self._calculate_interpolation_matrix(X)

        # Compute weights
        self.w = np.dot(np.linalg.pinv(G), y)

    def predict(self, X):
        G = self._calculate_interpolation_matrix(X)
        y_pred = np.dot(G, self.w)
        return np.where(y_pred >= 0.5, 1, 0), y_pred


# ======================
# STEP 4: TRAIN MODEL
# ======================
rbf = RBFNet(num_centers=20)
rbf.fit(X_train, y_train)
y_pred_class, y_pred_prob = rbf.predict(X_test)

# ======================
# STEP 5: EVALUATION
# ======================
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_class))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_class, digits=4))

# ======================
# STEP 6: ROC CURVE
# ======================
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f'RBF Classifier (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Credit Card Fraud Detection')
plt.legend()
plt.show()
