import numpy as np
import joblib
import os

np.random.seed(42)
n = 500

crater_depth        = np.random.uniform(0, 5000, n)
surface_temp        = np.random.uniform(0, 150, n)
solar_illumination  = np.random.uniform(0, 100, n)
slope_angle         = np.random.uniform(0, 90, n)
radar_backscatter   = np.random.uniform(-40, 0, n)
elevation           = np.random.uniform(-5000, 5000, n)
neutron_flux        = np.random.uniform(0, 500, n)
thermal_inertia     = np.random.uniform(0, 0.1, n)

X = np.column_stack([
    crater_depth, surface_temp, solar_illumination, slope_angle,
    radar_backscatter, elevation, neutron_flux, thermal_inertia
])

y = (
    (crater_depth / 5000) * 0.25 +
    ((150 - surface_temp) / 150) * 0.20 +
    (1 - solar_illumination / 100) * 0.15 +
    ((90 - slope_angle) / 90) * 0.10 +
    ((radar_backscatter + 40) / 40) * 0.10 +
    (neutron_flux / 500) * 0.10 +
    np.random.normal(0, 0.05, n)
)
y = np.clip(y, 0, 1)

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor(n_estimators=100, random_state=42))
])

pipeline.fit(X, y)

os.makedirs('models', exist_ok=True)
joblib.dump(pipeline, 'models/ice_model.joblib')
print("Model saved to models/ice_model.joblib")

pred = pipeline.predict(X[:3])
print("Sample predictions:", (pred * 100).round(1))