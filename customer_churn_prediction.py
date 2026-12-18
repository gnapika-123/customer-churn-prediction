"""
Customer Churn Prediction using Machine Learning
------------------------------------------------
Required dataset: customer_churn.csv
The CSV must contain a target column named "Churn".
This script supports common telecom churn datasets.

Install dependencies:
    pip install pandas numpy matplotlib seaborn scikit-learn

Run:
    python customer_churn_prediction.py
"""

from pathlib import Path
import warnings

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")


# ---------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------
DATA_FILE = Path(__file__).with_name("customer_churn.csv")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        "customer_churn.csv was not found. Place the dataset in the "
        "same folder as this Python file."
    )

df = pd.read_csv(DATA_FILE)

print("\nFirst five rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nDataset information:")
df.info()


# ---------------------------------------------------------
# 2. Clean dataset
# ---------------------------------------------------------
# Remove duplicate rows.
df = df.drop_duplicates().copy()

# Remove common identifier columns because they do not predict churn.
id_columns = [
    col for col in df.columns
    if col.strip().lower() in {"customerid", "customer_id", "id"}
]
df = df.drop(columns=id_columns, errors="ignore")

# Convert TotalCharges to numeric when present.
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

# Find the target column without depending on capitalization.
target_matches = [
    col for col in df.columns if col.strip().lower() == "churn"
]
if not target_matches:
    raise ValueError(
        "The dataset must contain a target column named 'Churn'."
    )
target_column = target_matches[0]

# Remove rows where the target is missing.
df = df.dropna(subset=[target_column]).copy()

# Normalize common churn labels to 0 and 1.
if df[target_column].dtype == "object":
    target_text = df[target_column].astype(str).str.strip().str.lower()
    target_map = {
        "yes": 1, "no": 0,
        "true": 1, "false": 0,
        "1": 1, "0": 0,
        "churn": 1, "not churn": 0,
    }
    mapped_target = target_text.map(target_map)

    if mapped_target.notna().all():
        y = mapped_target.astype(int)
    else:
        # Supports other two-class labels, assigning the second sorted
        # class to 1. Check the printed mapping before interpreting results.
        classes = sorted(target_text.unique())
        if len(classes) != 2:
            raise ValueError(
                "Churn must have two classes. Found: "
                + ", ".join(classes)
            )
        class_map = {classes[0]: 0, classes[1]: 1}
        print("\nTarget label mapping:", class_map)
        y = target_text.map(class_map).astype(int)
else:
    y = pd.to_numeric(df[target_column], errors="coerce")
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("The Churn target must contain exactly two classes.")
    y = y.astype(int)

X = df.drop(columns=[target_column])

if X.shape[1] == 0:
    raise ValueError("No feature columns found after removing the target.")

print("\nMissing values by column:")
print(X.isnull().sum())


# ---------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------
print("\nDescriptive statistics:")
print(df.describe(include="all"))

plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of customers")
plt.tight_layout()
plt.show()

# Plot a numerical feature against churn, when available.
numeric_columns_for_plot = X.select_dtypes(include="number").columns
if len(numeric_columns_for_plot) > 0:
    plot_column = (
        "MonthlyCharges"
        if "MonthlyCharges" in X.columns
        else numeric_columns_for_plot[0]
    )
    plt.figure(figsize=(7, 4))
    sns.boxplot(x=y, y=X[plot_column])
    plt.title(f"{plot_column} vs Customer Churn")
    plt.xlabel("Churn (0 = No, 1 = Yes)")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# 4. Split data into training and testing sets
# ---------------------------------------------------------
# Stratification preserves the class proportions in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)


# ---------------------------------------------------------
# 5. Preprocess numerical and categorical columns
# ---------------------------------------------------------
numeric_features = X_train.select_dtypes(include="number").columns.tolist()
categorical_features = X_train.select_dtypes(
    exclude="number"
).columns.tolist()

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features),
    ]
)


# ---------------------------------------------------------
# 6. Train and evaluate machine learning models
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    ),
}

trained_models = {}
results = []

for model_name, classifier in models.items():
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    model_pipeline.fit(X_train, y_train)
    predictions = model_pipeline.predict(X_test)

    trained_models[model_name] = model_pipeline

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append(
        {
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
        }
    )

    print("\n" + "=" * 55)
    print("Model:", model_name)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test, predictions, zero_division=0
        )
    )


# ---------------------------------------------------------
# 7. Compare model performance
# ---------------------------------------------------------
results_df = pd.DataFrame(results).sort_values(
    by="F1 Score", ascending=False
)

print("\nModel comparison:")
print(results_df.to_string(index=False))

plt.figure(figsize=(8, 4))
sns.barplot(data=results_df, x="Model", y="F1 Score")
plt.title("Model Performance Comparison (F1 Score)")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 8. Confusion matrix for the best model
# ---------------------------------------------------------
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]
best_predictions = best_model.predict(X_test)

print("\nBest model based on F1 Score:", best_model_name)

cm = confusion_matrix(y_test, best_predictions)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 9. Predict churn for a sample customer
# ---------------------------------------------------------
# This uses a real row from the held-out test set as an example.
sample_customer = X_test.iloc[[0]]
sample_prediction = best_model.predict(sample_customer)[0]

print("\nSample customer prediction:")
print("Predicted churn:", "Yes" if sample_prediction == 1 else "No")

if hasattr(best_model, "predict_proba"):
    probability = best_model.predict_proba(sample_customer)[0]
    churn_probability = probability[list(best_model.classes_).index(1)]
    print(f"Estimated churn probability: {churn_probability:.2%}")


print("\nProject completed successfully.")
