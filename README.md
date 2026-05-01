# 🏠 House Price Prediction using Regression Models

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)](https://xgboost.ai)

## 📌 Problem Statement

Predict residential house prices based on property features
like area, location, bedrooms, age, and furnishing — enabling
buyers, sellers, banks, and investors to make data-driven decisions.

## 🏭 Industry Relevance

- **Banks**: Estimate loan collateral value
- **Property Portals**: Show price estimates on listings
- **Investors**: Identify undervalued properties
- **Buyers/Sellers**: Negotiate fair prices

## 🛠️ Tech Stack

| Tool         | Purpose                    |
|--------------|----------------------------|
| Python 3.10  | Core language              |
| Pandas/NumPy | Data manipulation          |
| Seaborn/Matplotlib | Visualization        |
| Scikit-learn | ML models & preprocessing  |
| XGBoost      | Gradient boosting regressor|
| Joblib       | Model serialization        |

## 📊 Dataset

- **Type**: Synthetic (1,000 rows, generated in code)
- **Features**: area, bedrooms, bathrooms, location, age,
  parking, furnishing, floor, total_floors
- **Target**: price (₹ INR)

## 🤖 Models Trained

| Model              | MAE (₹)      | R² Score |
|--------------------|-------------|----------|
| Linear Regression  | ~4,50,000   | ~0.76    |
| Decision Tree      | ~2,80,000   | ~0.85    |
| Random Forest      | ~1,90,000   | ~0.92    |
| **XGBoost**        | **~1,70,000**| **~0.94**|

## 📈 Screenshots

### Price Distribution
![price distribution](outputs/plots/price_distribution.png)

### Correlation Heatmap
![heatmap](outputs/plots/correlation_heatmap.png)

### Actual vs Predicted
![actual vs Predicted](outputs/plots/actual_vs_predicted.png)

### Feature Importance
![feature importance](outputs/plots/feature_importance.png)

## Dashboard outputs 
![](images/web1.png)

![](images/web2.png)


## 🚀 How to Run

```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction-ml.git
cd house-price-prediction-ml
pip install -r requirements.txt
python main.py
```

## 🎓 Learning Outcomes

- End-to-end ML regression pipeline
- Feature engineering and categorical encoding
- Model comparison using MAE, RMSE, R²
- Data visualization with Seaborn/Matplotlib
- Model serialization with Joblib
- GitHub project documentation

## 👤 Author

**Seethaka Rakshitha** — Data Science Student  
📧 seethakarakshitha901@email.com | 🔗 LinkedIn | 🐙 GitHub
