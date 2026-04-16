import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------
# Load the telecom churn dataset
# ----------------------------------------------------
df = pd.read_csv("telecom_churn.csv")

# Separate features and target
# customer_id is only an identifier, so we drop it
X = df.drop(columns=["customer_id", "churned"])
y = df["churned"]

# Identify categorical and numeric columns
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = [col for col in X.columns if col not in categorical_cols]

# ----------------------------------------------------
# Build preprocessing
# - Scale numeric features
# - One-hot encode categorical features
# ----------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# ----------------------------------------------------
# Build the model pipeline
# Logistic regression is the model required for this task
# ----------------------------------------------------
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000, solver="liblinear")),
    ]
)

# ----------------------------------------------------
# Cross-validation strategy
# StratifiedKFold is important because the target is imbalanced
# ----------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# At least 5 different training sizes are required
train_sizes = np.array([0.1, 0.3, 0.5, 0.7, 1.0])

# ----------------------------------------------------
# Why ROC-AUC?
# The telecom churn dataset is imbalanced, so plain accuracy can be misleading.
# ROC-AUC evaluates how well the model separates churners from non-churners
# across decision thresholds.
# ----------------------------------------------------
train_sizes_abs, train_scores, validation_scores = learning_curve(
    estimator=model,
    X=X,
    y=y,
    train_sizes=train_sizes,
    cv=cv,
    scoring="roc_auc",
    n_jobs=1,
    shuffle=True,
    random_state=42,
)

# Compute means and standard deviations across folds
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)

validation_mean = validation_scores.mean(axis=1)
validation_std = validation_scores.std(axis=1)

# Print the numeric summary
print("Training sizes:", train_sizes_abs)
print("Training ROC-AUC mean:", np.round(train_mean, 4))
print("Training ROC-AUC std :", np.round(train_std, 4))
print("Validation ROC-AUC mean:", np.round(validation_mean, 4))
print("Validation ROC-AUC std :", np.round(validation_std, 4))

# ----------------------------------------------------
# Plot the learning curve
# ----------------------------------------------------
plt.figure(figsize=(9, 6))

plt.plot(train_sizes_abs, train_mean, marker="o", label="Training ROC-AUC")
plt.plot(train_sizes_abs, validation_mean, marker="o", label="Validation ROC-AUC")

# Shaded confidence bands (+/- 1 std)
plt.fill_between(
    train_sizes_abs,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.2,
)

plt.fill_between(
    train_sizes_abs,
    validation_mean - validation_std,
    validation_mean + validation_std,
    alpha=0.2,
)

plt.title("Learning Curve: Logistic Regression on Telecom Churn")
plt.xlabel("Training Set Size")
plt.ylabel("ROC-AUC")
plt.ylim(0.5, 0.9)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

# Save the plot
plt.savefig("learning_curve_plot.png", dpi=200)
plt.show()
