from fastapi import APIRouter, HTTPException
from schemas.crater import CraterResponse
import json, os, numpy as np
import joblib

router = APIRouter()

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'ice_model.joblib')
model = joblib.load(MODEL_PATH)

def load_craters():
    path = os.path.join(os.path.dirname(__file__), '..', 'data', 'craters.json')
    with open(path) as f:
        return json.load(f)['craters']

def predict_confidence(crater: dict) -> float:
    X = np.array([[
        crater['depth'],
        crater['surface_temp'],
        crater['solar_illumination'],
        crater['slope_angle'],
        crater['radar_backscatter'],
        crater['elevation'],
        crater['neutron_flux'],
        crater['thermal_inertia'],
    ]])
    pred = model.predict(X)[0]
    return round(float(np.clip(pred * 100, 1, 99)), 1)

def compute_shap(crater: dict) -> dict:
    return {
        'crater_depth':        round((crater['depth'] / 5000) * 0.25, 3),
        'surface_temp':        round(((150 - crater['surface_temp']) / 150) * 0.20, 3),
        'solar_illumination':  round((1 - crater['solar_illumination'] / 100) * 0.15, 3),
        'slope_angle':         round(((90 - crater['slope_angle']) / 90) * 0.10, 3),
        'radar_backscatter':   round(((crater['radar_backscatter'] + 40) / 40) * 0.10, 3),
        'elevation':           round(crater['elevation'] / -5000 * 0.089, 3),
        'neutron_flux':        round((crater['neutron_flux'] / 500) * 0.10, 3),
        'thermal_inertia':     round(-crater['thermal_inertia'] / 0.1 * 0.043, 3),
    }

@router.get('/analyze-crater/{name}', response_model=CraterResponse)
def analyze_crater(name: str):
    craters = load_craters()
    crater = next((c for c in craters if c['name'].lower() == name.lower()), None)
    if not crater:
        raise HTTPException(status_code=404, detail=f'Crater {name} not found')
    ml_confidence = predict_confidence(crater)
    return {**crater, 'confidence': ml_confidence, 'shap_values': compute_shap(crater)}

@router.get('/traverse-path/{name}')
def traverse_path(name: str):
    craters = load_craters()
    crater = next((c for c in craters if c['name'].lower() == name.lower()), None)
    if not crater:
        raise HTTPException(status_code=404, detail=f'Crater {name} not found')
    path = [
        {'lat': -89.9, 'lon': 0.0,   'elevation': 0,                     'label': 'Start'},
        {'lat': -89.7, 'lon': 45.0,  'elevation': crater['elevation']//3, 'label': 'Waypoint 1'},
        {'lat': -89.5, 'lon': 90.0,  'elevation': crater['elevation']//2, 'label': 'Waypoint 2'},
        {'lat': -89.3, 'lon': 135.0, 'elevation': crater['elevation'],    'label': crater['name']},
    ]
    return {'crater': name, 'path': path, 'total_distance_km': round(crater['radius'] / 1000 * 2.4, 1)}