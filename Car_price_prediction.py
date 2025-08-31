# car_price_prediction.py  (or paste into a Jupyter cell)
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings("ignore")
plt.style.use('ggplot')

# ---------------------------
# 1) Load data
# ---------------------------
DATA_PATH = "C:/Users/mridu/OneDrive/Desktop/practice/CodeAlpha/cardata.csv"  
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Download from Kaggle and place it here.")

df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.head())


# ---------------------------
# 2) Quick EDA
# ---------------------------
print("\nInfo:")
df.info()
print("\nMissing values:")
print(df.isna().sum().sort_values(ascending=False).head(20))

# Basic stats for numeric columns
print(df.describe().T)

# Visualize target distribution (assuming price column is 'price' or similar)
if 'price' in df.columns:
    target_col = 'price'
else:
    # Print column names if not sure
    print("Columns:", df.columns.tolist())
    # You must set the target variable name here:
    target_col = input("Enter the target column name for price: ").strip()

plt.figure(figsize=(8,4))
sns.histplot(df[target_col].dropna(), kde=True)
plt.title('Price Distribution')
plt.xlabel('Price')
plt.show()

# ---------------------------
# 3) Feature engineering ideas
# ---------------------------
# Common useful features (adapt based on your dataset columns)
# - If 'year' column exists -> compute 'age'
# - If 'mileage' exists -> maybe log-transform if skewed
# - Brand/model extraction
# - Convert categorical columns to categories

# Example:
if 'year' in df.columns:
    df['car_age'] = (pd.Timestamp.now().year) - df['year']

# If there's a column like 'kms_driven' or 'mileage' use it:
for c in ['kms_driven', 'mileage']:
    if c in df.columns:
        # Convert to numeric if strings exist
        df[c] = pd.to_numeric(df[c].astype(str).str.replace('[^0-9.]', ''), errors='coerce')

# Convert obvious categorical columns to string
cat_candidates = []
for c in df.columns:
    if df[c].dtype == 'object' and c != target_col:
        cat_candidates.append(c)
print("Categorical candidates:", cat_candidates)

# ---------------------------
# 4) Preprocessing pipeline
# ---------------------------
# Choose features: drop columns that are IDs or irrelevant
drop_cols = []
# Example, if columns like 'name' or 'description' not helpful:
for col in ['name', 'description', 'seller', 'id']:
    if col in df.columns:
        drop_cols.append(col)

# Build feature list: numeric & categorical
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c not in [target_col] + drop_cols]
categorical_cols = [c for c in cat_candidates if c not in drop_cols]

print("Numeric cols:", numeric_cols)
print("Categorical cols:", categorical_cols)
print("Dropping:", drop_cols)

# Impute missing values (simple approach)
from sklearn.impute import SimpleImputer
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, numeric_cols),
    ('cat', cat_transformer, categorical_cols)
], remainder='drop')

# ---------------------------
# 5) Train/test split
# ---------------------------
df_model = df.drop(columns=drop_cols)
# Drop rows with missing target
df_model = df_model.dropna(subset=[target_col])
X = df_model.drop(columns=[target_col])
y = df_model[target_col].astype(float)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# ---------------------------
# 6) Train baseline model: Linear Regression
# ---------------------------
lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('regressor', LinearRegression())])
lr_pipeline.fit(X_train, y_train)
y_pred = lr_pipeline.predict(X_test)

def print_metrics(y_true, y_pred, name="Model"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    r2 = r2_score(y_true, y_pred)
    print(f"{name} -> MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.3f}")

print_metrics(y_test, y_pred, "LinearRegression")

# ---------------------------
# 7) RandomForest (stronger baseline)
# ---------------------------
rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))])
rf_pipeline.fit(X_train, y_train)
y_pred_rf = rf_pipeline.predict(X_test)
print_metrics(y_test, y_pred_rf, "RandomForest (n=100)")

# Feature importance (postprocessing requires getting feature names)
# Get feature names after one-hot
def get_feature_names(preprocessor):
    num_features = numeric_cols
    cat_features = []
    if categorical_cols:
        ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
        cat_names = ohe.get_feature_names_out(categorical_cols).tolist()
        cat_features = cat_names
    return num_features + cat_features

feature_names = get_feature_names(preprocessor)
importances = rf_pipeline.named_steps['regressor'].feature_importances_
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(20)
print(feat_imp)
plt.figure(figsize=(8,6))
feat_imp.plot(kind='barh')
plt.gca().invert_yaxis()
plt.title('Top 20 Feature Importances (RandomForest)')
plt.show()

# ---------------------------
# 8) XGBoost (if available)
# ---------------------------
xgb_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('regressor', xgb.XGBRegressor(objective='reg:squarederror', n_estimators=200, random_state=42, n_jobs=-1))])
xgb_pipeline.fit(X_train, y_train)
y_pred_xgb = xgb_pipeline.predict(X_test)
print_metrics(y_test, y_pred_xgb, "XGBoost")

# ---------------------------
# 9) Cross validation (example)
# ---------------------------
cv_scores = cross_val_score(rf_pipeline, X_train, y_train, scoring='neg_root_mean_squared_error', cv=5, n_jobs=-1)
print("RF CV RMSE (train):", -cv_scores.mean(), "std:", cv_scores.std())

# ---------------------------
# 10) Hyperparameter tuning (RandomizedSearch example for RF)
# ---------------------------
param_dist = {
    'regressor__n_estimators': [100, 200, 350],
    'regressor__max_depth': [None, 10, 25, 40],
    'regressor__min_samples_split': [2, 5, 10],
    'regressor__min_samples_leaf': [1, 2, 4]
}
rs = RandomizedSearchCV(rf_pipeline, param_distributions=param_dist, n_iter=12, cv=3, scoring='neg_root_mean_squared_error', n_jobs=-1, random_state=42)
rs.fit(X_train, y_train)
print("Best params:", rs.best_params_)
best_rf = rs.best_estimator_
y_pred_best = best_rf.predict(X_test)
print_metrics(y_test, y_pred_best, "RandomForest (tuned)")

# ---------------------------
# 11) Save the best model
# ---------------------------
# choose best among rf/xgb based on test RMSE
models = {
    'linear': lr_pipeline,
    'rf': rf_pipeline,
    'xgb': xgb_pipeline,
    'rf_tuned': best_rf
}
# Example: choose rf_tuned
joblib.dump(best_rf, 'models/rf_tuned.joblib')
print("Saved model to models/rf_tuned.joblib")

# ---------------------------
# 12) Plot predictions vs actual
# ---------------------------
plt.figure(figsize=(7,7))
plt.scatter(y_test, y_pred_best, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted (RF tuned)')
plt.show()
