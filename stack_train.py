import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor
from sklearn.model_selection import cross_val_score
from scipy.stats import randint
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV
import pickle


# Load the data
df = pd.read_csv("insurance.csv")
print(df.shape)
print(df.head())


# Separate Features and Target
X = df.drop("charges", axis=1) # Features
y = df["charges"] # Target

# Saperating the data according to their type
numeric_features = X.select_dtypes(include = ['int64','float64']).columns
categorical_features = X.select_dtypes(include = ['object']).columns
print(numeric_features)
print(categorical_features)

# Preprocessing Pipeline

# For Numeric Features
num_transformer = Pipeline(
    steps=[
        ("scale", StandardScaler())
    ]
)

# For Categorical Features
cat_transformer = Pipeline(
    steps=[
        ("encoder", OneHotEncoder(handle_unknown='ignore'))
    ]
)

#combine preprocessor pipeline
preprocessor = ColumnTransformer(
    transformers= [
        ('num',num_transformer,numeric_features),
        ('cat',cat_transformer,categorical_features)
        ]
    )


# Check my Dataset after being Processed
X_preprocessed = preprocessor.fit_transform(X)
feature_names = preprocessor.get_feature_names_out()
print(feature_names)


# Base Learners
poly_reg = Pipeline(steps=[
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('ridge', Ridge())
    ])
rf_reg = RandomForestRegressor(n_estimators=485, max_depth=5, min_samples_split=5, random_state=42) 
gb_reg = GradientBoostingRegressor(n_estimators=487, max_depth=5, min_samples_split=2, random_state=42)



stacking_reg = StackingRegressor(
    estimators= [
        ('poly', poly_reg),
        ('rf', rf_reg),
        ('gb', gb_reg)
    ],
    final_estimator= Ridge(alpha=56.7)
    )


stacking_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model',stacking_reg)
    ])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size = 0.2, 
    random_state=42)

stacking_pipeline.fit(X_train, y_train)

y_pred = stacking_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R2  : {r2:.4f}")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")


filename = "stack_ensemble_model.pkl"

with open( filename, "wb" ) as file:
  pickle.dump(stacking_pipeline, file)


print(f"{filename} File Saved Successfully")