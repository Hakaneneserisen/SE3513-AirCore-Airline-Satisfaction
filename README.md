# Airline Passenger Satisfaction Prediction Using Machine Learning

**Course:** SE3513 – Introduction to Machine Learning  
**Group:** AirCore  
**Members:**
- Beyda Eren (220717062)
- Hakan Enes Erişen (220717605)

## Project Overview
This project predicts whether an airline passenger is **satisfied** or **dissatisfied** based on travel details, service ratings, and flight data using multiple machine learning classification algorithms.

## Dataset
- **Source:** [Kaggle – Airline Satisfaction Data](https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k)
- **Instances:** 129,880 records
- **Features:** 21 input features (numerical & categorical) + 1 target variable (`satisfaction`)
- **Known Issues:** 393 missing values in `Arrival Delay in Minutes`, moderate class imbalance.

## Planned Pipeline
1. **Preprocessing:** Missing value imputation, categorical encoding, feature scaling, outlier analysis, and stratified train-test splitting.
2. **Modeling:** Comparison of multiple classification models (e.g., Logistic Regression, Random Forest, XGBoost, KNN).
3. **Evaluation:** Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt 
```