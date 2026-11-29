import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_curve, auc

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

os.makedirs("outputs/plots", exist_ok=True)

df = pd.read_csv("data/data.csv")
target_col = df.columns[-1]

X = df.drop(columns=[target_col])
y = df[target_col].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)

# feature importance
xgb_pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1))
])
rf_pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42, n_jobs=-1))
])

xgb_pipe.fit(X_train, y_train)
rf_pipe.fit(X_train, y_train)

feature_names = xgb_pipe.named_steps["preprocessor"].get_feature_names_out()
clean_names = [name.replace("num__", "").replace("cat__", "") for name in feature_names]

xgb_imp = pd.Series(xgb_pipe.named_steps["classifier"].feature_importances_, index=clean_names).sort_values(ascending=False)
rf_imp = pd.Series(rf_pipe.named_steps["classifier"].feature_importances_, index=clean_names).sort_values(ascending=False)

print("Top 10 features (XGBoost):")
print(xgb_imp.head(10).round(4))
print("\nTop 10 features (Random Forest):")
print(rf_imp.head(10).round(4))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.barplot(x=xgb_imp.head(10).values, y=xgb_imp.head(10).index, ax=axes[0], hue=xgb_imp.head(10).index, palette="viridis", legend=False)
axes[0].set_title("Top 10 Feature Importances (XGBoost)")
axes[0].set_xlabel("Importance")

sns.barplot(x=rf_imp.head(10).values, y=rf_imp.head(10).index, ax=axes[1], hue=rf_imp.head(10).index, palette="magma", legend=False)
axes[1].set_title("Top 10 Feature Importances (Random Forest)")
axes[1].set_xlabel("Importance")

plt.tight_layout()
plt.savefig("outputs/plots/feature_importance.png", dpi=150)
plt.close()

# roc curves
roc_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(criterion="entropy", random_state=42),
    "MLP Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", batch_size=256, max_iter=40, early_stopping=True, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
    "Voting Ensemble": VotingClassifier(
        estimators=[
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", batch_size=256, max_iter=40, early_stopping=True, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42, n_jobs=-1)),
            ("xgb", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1))
        ],
        voting="soft",
        n_jobs=-1
    )
}

plt.figure(figsize=(9, 7))
for name, model in roc_models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
    pipe.fit(X_train, y_train)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.4f})")

plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/plots/roc_curves.png", dpi=150)
plt.close()

# fold cross validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\n5-Fold CV (F1-Score):")
for name, pipe in [("XGBoost", xgb_pipe), ("Random Forest", rf_pipe)]:
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1", n_jobs=-1)
    print(f"{name}: {scores.mean():.4f} (+/- {scores.std():.4f})")