# Airline Passenger Satisfaction Prediction

SE3513 – Introduction to Machine Learning course project by Group AirCore.

**Group Members:**
- Beyda Eren (220717062)
- Hakan Enes Erişen (220717605)

## About the Project
In this project, we predict whether an airline passenger is satisfied or dissatisfied based on their flight details and service ratings. We tested 9 different classification models and compared their accuracy, precision, recall, F1-score, and training times.

## Dataset
We used the [Airline Satisfaction Data](https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k) from Kaggle (129,880 rows, 21 features, 1 binary target column: `satisfaction`).

During EDA, we noticed 393 missing values in `Arrival Delay in Minutes` and a moderate class imbalance in the target variable. For preprocessing, we used a `scikit-learn` pipeline with:
- Median imputation for missing numerical values
- One-Hot Encoding for categorical features
- StandardScaler for numerical features
- 80/20 stratified train-test split

## Results

| Model | Accuracy | Precision | Recall | F1-Score | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Voting Ensemble | 0.9618 | 0.9709 | 0.9403 | 0.9553 | 8.99 |
| XGBoost | 0.9605 | 0.9672 | 0.9410 | 0.9539 | 0.42 |
| Random Forest | 0.9595 | 0.9687 | 0.9370 | 0.9526 | 0.89 |
| Bagging | 0.9576 | 0.9670 | 0.9343 | 0.9503 | 4.33 |
| MLP Neural Network | 0.9562 | 0.9649 | 0.9330 | 0.9487 | 6.14 |
| Decision Tree | 0.9442 | 0.9366 | 0.9349 | 0.9357 | 0.48 |
| AdaBoost | 0.9193 | 0.9108 | 0.9026 | 0.9067 | 4.72 |
| Logistic Regression | 0.8738 | 0.8694 | 0.8349 | 0.8518 | 0.24 |
| Linear SVM | 0.8738 | 0.8704 | 0.8338 | 0.8517 | 0.42 |

We also ran 5-fold stratified cross-validation on our top single models to check consistency:
- **XGBoost:** 0.9551 (± 0.0009) F1-score
- **Random Forest:** 0.9542 (± 0.0012) F1-score

## Takeaways
- Voting Ensemble achieved the highest overall score (96.18% accuracy), while XGBoost got almost the same result (96.05%) in just 0.42 seconds.
- Tree-based ensembles and MLP performed much better than linear models (Logistic Regression and Linear SVM stayed around 87.4%).
- According to both XGBoost and Random Forest feature importances, **Online boarding**, **Inflight wifi service**, **Type of Travel**, and **Class** have the biggest impact on passenger satisfaction.

## Plots
![Model Comparison](outputs/plots/model_comparison.png)
![Feature Importance](outputs/plots/feature_importance.png)
![ROC Curves](outputs/plots/roc_curves.png)
![Confusion Matrices](outputs/plots/confusion_matrices.png)

## How to Run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/eda.py
python src/train.py
python src/analysis.py