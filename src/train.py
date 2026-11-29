import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

os.makedirs("outputs/plots", exist_ok=True)


df = pd.read_csv("data/data.csv")
target_col = df.columns[-1]

X = df.drop(columns=[target_col])
y = df[target_col].astype(int)

# Stratified Train-Test 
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

# Sınıflandırma
models = {
    "Logistic Regression (W2)": LogisticRegression(max_iter=1000, random_state=42),
    "MLP Neural Network (W3)": MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", batch_size=256,
        max_iter=40, early_stopping=True, random_state=42
    ),
    "Decision Tree - Entropy (W4)": DecisionTreeClassifier(criterion="entropy", random_state=42),
    "Bagging Classifier (W5)": BaggingClassifier(
        estimator=DecisionTreeClassifier(criterion="entropy", random_state=42),
        n_estimators=50, random_state=42, n_jobs=-1
    ),
    "Random Forest - Entropy (W5)": RandomForestClassifier(
        n_estimators=100, criterion="entropy", random_state=42, n_jobs=-1
    ),
    "AdaBoost (W5)": AdaBoostClassifier(n_estimators=100, random_state=42),
    "XGBoost - Boosting (W5+)": XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
    "Linear SVM - Soft Margin (W6)": LinearSVC(C=1.0, random_state=42, max_iter=2000),
    "Voting Ensemble (W5)": VotingClassifier(
        estimators=[
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", batch_size=256, max_iter=40, early_stopping=True, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42, n_jobs=-1)),
            ("xgb", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1))
        ],
        voting="soft",
        n_jobs=-1
    )
}

results = []

# 5. Eğitim ve Değerlendirme 
fig, axes = plt.subplots(3, 3, figsize=(18, 15))
axes = axes.flatten()

for idx, (name, model) in enumerate(models.items()):
    start_time = time.time()
    print(f"[{idx+1}/{len(models)}] Eğitiliyor: {name}...")
    
    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])
    
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    elapsed = time.time() - start_time
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "Time (s)": round(elapsed, 2)
    })
    
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
                xticklabels=["Dissat. (0)", "Sat. (1)"],
                yticklabels=["Dissat. (0)", "Sat. (1)"])
    axes[idx].set_title(f"{name}\nAcc: {acc:.4f} | F1: {f1:.4f}")
    axes[idx].set_xlabel("Predicted")
    axes[idx].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("outputs/plots/confusion_matrices.png", dpi=150)
plt.close()

# Sonuçlar
results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False)
print("\n=== 9 MODEL KARŞILAŞTIRMA SONUÇLARI ===")
print(results_df.to_string(index=False))
results_df.to_csv("outputs/model_results.csv", index=False)

# Karşılaştırma 
plt.figure(figsize=(11, 6))
sns.barplot(data=results_df, x="F1-Score", y="Model", hue="Model", palette="viridis", legend=False)
plt.xlim(0.75, 1.0)
plt.title("Classification Models Comparison (F1-Score)")
plt.tight_layout()
plt.savefig("outputs/plots/model_comparison.png", dpi=150)
plt.close()

print("\nBitti! Tüm sonuçlar 'outputs/model_results.csv' ve 'outputs/plots/' klasörüne kaydedildi.")