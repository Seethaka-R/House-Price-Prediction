# ============================================================
# House Price Prediction using Regression Models
# Author: [Your Name] | GitHub: [your-handle]
# ============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import joblib
import os, warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# 1. CREATE OUTPUT DIRECTORIES
# ──────────────────────────────────────────────
for folder in ['data/raw','data/processed','models','outputs/plots']:
    os.makedirs(folder, exist_ok=True)

# ──────────────────────────────────────────────
# 2. GENERATE SYNTHETIC DATASET
# ──────────────────────────────────────────────
np.random.seed(42)
n = 1000

locations    = ['Koramangala','Indiranagar','Whitefield',
                'HSR Layout','Marathahalli','JP Nagar',
                'Bannerghatta','Yelahanka']
loc_premium  = {'Koramangala':1.35,'Indiranagar':1.30,
                'Whitefield':1.20,'HSR Layout':1.25,
                'Marathahalli':1.10,'JP Nagar':1.05,
                'Bannerghatta':0.95,'Yelahanka':0.90}

area         = np.random.randint(400, 3500, n)
bedrooms     = np.random.choice([1,2,3,4,5], n, p=[0.1,0.35,0.35,0.15,0.05])
bathrooms    = np.clip(bedrooms + np.random.choice([0,1], n), 1, 6)
location     = np.random.choice(locations, n)
age          = np.random.randint(0, 30, n)
parking      = np.random.choice([0,1,2], n, p=[0.2,0.5,0.3])
furnishing   = np.random.choice(['Unfurnished','Semi','Furnished'],
                                 n, p=[0.3,0.4,0.3])
floor        = np.random.randint(0, 20, n)
total_floors = floor + np.random.randint(1, 10, n)

# Price formula with realistic noise
furn_mult = {'Unfurnished':1.0,'Semi':1.08,'Furnished':1.16}
base_price = (
    area * 5500
    + bedrooms * 200000
    + bathrooms * 80000
    - age * 15000
    + parking * 50000
    + floor * 10000
)
price = np.array([
    base_price[i]
    * loc_premium[location[i]]
    * furn_mult[furnishing[i]]
    * np.random.uniform(0.90, 1.10)
    for i in range(n)
]).astype(int)

df = pd.DataFrame({
    'area': area, 'bedrooms': bedrooms, 'bathrooms': bathrooms,
    'location': location, 'age_years': age, 'parking': parking,
    'furnishing': furnishing, 'floor': floor,
    'total_floors': total_floors, 'price': price
})
df.to_csv('data/raw/housing_data.csv', index=False)
print(f"✅ Dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# ──────────────────────────────────────────────
# 3. DATA CLEANING
# ──────────────────────────────────────────────
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# Remove outliers using IQR
Q1, Q3 = df['price'].quantile(0.25), df['price'].quantile(0.75)
IQR    = Q3 - Q1
df     = df[(df['price'] >= Q1 - 1.5*IQR) &
            (df['price'] <= Q3 + 1.5*IQR)]

df.to_csv('data/processed/housing_clean.csv', index=False)
print(f"\n✅ After cleaning: {df.shape[0]} rows")

# ──────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ──────────────────────────────────────────────
df['price_per_sqft']  = df['price'] / df['area']
df['bath_bed_ratio']  = df['bathrooms'] / df['bedrooms']
df['floors_remaining'] = df['total_floors'] - df['floor']
df['age_category']    = pd.cut(df['age_years'],
                               bins=[0,5,15,30],
                               labels=['New','Mid','Old'])

# Encode categorical columns
le = LabelEncoder()
for col in ['location', 'furnishing', 'age_category']:
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))

FEATURES = ['area','bedrooms','bathrooms','age_years','parking',
            'floor','total_floors','bath_bed_ratio',
            'floors_remaining','location_enc','furnishing_enc',
            'age_category_enc']
TARGET   = 'price'

X = df[FEATURES]
y = df[TARGET]

# ──────────────────────────────────────────────
# 5. EDA — EXPLORATORY DATA ANALYSIS
# ──────────────────────────────────────────────
# 5a. Price distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df['price']/1e6, bins=30, kde=True, ax=axes[0], color='steelblue')
axes[0].set_title('Price Distribution (₹ Millions)')
axes[0].set_xlabel('Price (M)')
sns.histplot(np.log1p(df['price']), bins=30, kde=True, ax=axes[1], color='teal')
axes[1].set_title('Log-Price Distribution')
plt.tight_layout()
plt.savefig('outputs/plots/price_distribution.png', dpi=150)
plt.close(); print("✅ Saved: price_distribution.png")

# 5b. Price vs Area scatter
plt.figure(figsize=(8, 5))
scatter = plt.scatter(df['area'], df['price']/1e6,
                      c=df['bedrooms'], cmap='viridis',
                      alpha=0.5, edgecolors='none')
plt.colorbar(scatter, label='Bedrooms')
plt.xlabel('Area (sqft)'); plt.ylabel('Price (₹ Millions)')
plt.title('Price vs Area (color = bedrooms)')
plt.tight_layout()
plt.savefig('outputs/plots/price_vs_area.png', dpi=150)
plt.close(); print("✅ Saved: price_vs_area.png")

# 5c. Correlation heatmap
plt.figure(figsize=(10, 7))
corr = df[FEATURES + [TARGET]].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            square=True, linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('outputs/plots/correlation_heatmap.png', dpi=150)
plt.close(); print("✅ Saved: correlation_heatmap.png")

# 5d. Price by Location
loc_price = df.groupby('location')['price'].median().sort_values()
plt.figure(figsize=(8, 5))
loc_price.plot(kind='barh', color='steelblue')
plt.xlabel('Median Price (₹)'); plt.title('Median House Price by Location')
plt.tight_layout()
plt.savefig('outputs/plots/price_by_location.png', dpi=150)
plt.close(); print("✅ Saved: price_by_location.png")

# ──────────────────────────────────────────────
# 6. TRAIN-TEST SPLIT & SCALING
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ──────────────────────────────────────────────
# 7. MODEL TRAINING
# ──────────────────────────────────────────────
models = {
    'Linear Regression' : LinearRegression(),
    'Decision Tree'     : DecisionTreeRegressor(max_depth=8, random_state=42),
    'Random Forest'     : RandomForestRegressor(n_estimators=200,
                                                max_depth=12,
                                                random_state=42, n_jobs=-1),
    'XGBoost'           : xgb.XGBRegressor(n_estimators=300,
                                            learning_rate=0.08,
                                            max_depth=6, subsample=0.8,
                                            random_state=42,
                                            verbosity=0)
}

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    preds = model.predict(X_test_sc)
    mae   = mean_absolute_error(y_test, preds)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    r2    = r2_score(y_test, preds)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2,
                     'preds': preds, 'model': model}
    print(f"\n{name}:\n  MAE:  ₹{mae:>12,.0f}"
          f"\n  RMSE: ₹{rmse:>12,.0f}\n  R²:   {r2:.4f}")

# ──────────────────────────────────────────────
# 8. SAVE BEST MODEL
# ──────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['R2'])
print(f"\n🏆 Best Model: {best_name} (R² = {results[best_name]['R2']:.4f})")
joblib.dump(results[best_name]['model'], 'models/best_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print("✅ Model saved to models/best_model.pkl")

# ──────────────────────────────────────────────
# 9. VISUALIZATION — MODEL COMPARISON
# ──────────────────────────────────────────────
# 9a. Model comparison bar chart
res_df = pd.DataFrame({k: {m: results[k][m]
                             for m in ['MAE','RMSE','R2']}
                        for k in results}).T
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
colors = ['#5c8fd6','#e07b45','#5ab788','#cc6699']
for i, metric in enumerate(['MAE','RMSE','R2']):
    axes[i].bar(res_df.index, res_df[metric], color=colors)
    axes[i].set_title(metric, fontsize=13)
    axes[i].tick_params(axis='x', rotation=20)
    axes[i].grid(axis='y', alpha=0.3)
plt.suptitle('Model Comparison: MAE · RMSE · R²', fontsize=14)
plt.tight_layout()
plt.savefig('outputs/plots/model_comparison.png', dpi=150)
plt.close(); print("✅ Saved: model_comparison.png")

# 9b. Actual vs Predicted (best model)
best_preds = results[best_name]['preds']
plt.figure(figsize=(7, 6))
plt.scatter(y_test/1e6, best_preds/1e6, alpha=0.4,
            edgecolors='none', color='steelblue')
lims = [min(y_test.min(), best_preds.min())/1e6,
        max(y_test.max(), best_preds.max())/1e6]
plt.plot(lims, lims, 'r--', linewidth=1.5)
plt.xlabel('Actual Price (₹M)'); plt.ylabel('Predicted Price (₹M)')
plt.title(f'Actual vs Predicted — {best_name}')
plt.tight_layout()
plt.savefig('outputs/plots/actual_vs_predicted.png', dpi=150)
plt.close(); print("✅ Saved: actual_vs_predicted.png")

# 9c. Feature importance (Random Forest or XGBoost)
imp_model = results['Random Forest']['model']
fi = pd.Series(imp_model.feature_importances_, index=FEATURES)
fi = fi.sort_values(ascending=True)
plt.figure(figsize=(8, 6))
fi.plot(kind='barh', color='steelblue')
plt.xlabel('Importance'); plt.title('Feature Importance — Random Forest')
plt.tight_layout()
plt.savefig('outputs/plots/feature_importance.png', dpi=150)
plt.close(); print("✅ Saved: feature_importance.png")

# 9d. Residual plot
residuals = y_test - best_preds
plt.figure(figsize=(8, 5))
plt.scatter(best_preds/1e6, residuals/1e6,
            alpha=0.4, color='coral', edgecolors='none')
plt.axhline(0, color='black', linewidth=1, linestyle='--')
plt.xlabel('Predicted Price (₹M)'); plt.ylabel('Residual (₹M)')
plt.title('Residual Plot')
plt.tight_layout()
plt.savefig('outputs/plots/residual_plot.png', dpi=150)
plt.close(); print("✅ Saved: residual_plot.png")

# ──────────────────────────────────────────────
# 10. PRICE PREDICTION — NEW HOUSE INPUT
# ──────────────────────────────────────────────
def predict_house_price(area, bedrooms, bathrooms, location_name,
                        age_years, parking, furnishing_type,
                        floor_num, total_floors_num):
    """Predict price for a new house using the saved best model."""
    model  = joblib.load('models/best_model.pkl')
    scaler = joblib.load('models/scaler.pkl')

    loc_map  = {l:i for i,l in enumerate(sorted(locations))}
    furn_map = {'Furnished':0,'Semi':1,'Unfurnished':2}

    data = {
        'area':             [area],
        'bedrooms':         [bedrooms],
        'bathrooms':        [bathrooms],
        'age_years':        [age_years],
        'parking':          [parking],
        'floor':            [floor_num],
        'total_floors':     [total_floors_num],
        'bath_bed_ratio':   [bathrooms/bedrooms],
        'floors_remaining': [total_floors_num - floor_num],
        'location_enc':     [loc_map.get(location_name, 0)],
        'furnishing_enc':   [furn_map.get(furnishing_type, 1)],
        'age_category_enc': [0 if age_years<=5 else
                              1 if age_years<=15 else 2]
    }
    X_new = pd.DataFrame(data)[FEATURES]
    X_sc  = scaler.transform(X_new)
    price = model.predict(X_sc)[0]
    return int(price)

# Example prediction
sample = predict_house_price(
    area=1200, bedrooms=3, bathrooms=2,
    location_name='HSR Layout', age_years=5,
    parking=1, furnishing_type='Semi',
    floor_num=3, total_floors_num=8
)
print(f"\n{'='*50}")
print(f"  SAMPLE PREDICTION")
print(f"  Area: 1200 sqft | 3 BHK | HSR Layout")
print(f"  Estimated Price: ₹{sample:,.0f}")
print(f"  (~₹{sample/1e6:.2f} Million)")
print(f"{'='*50}")

# Save results summary
res_df.to_csv('outputs/results.csv')
print("\n✅ Project complete! All outputs saved.")