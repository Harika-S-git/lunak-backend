from fastapi import APIRouter
from schemas.whatif import WhatIfRequest, WhatIfResponse
import json, os, numpy as np
import joblib

router = APIRouter()

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'ice_model.joblib')
model = joblib.load(MODEL_PATH)

def load_craters():
    path = os.path.join(os.path.dirname(__file__), '..', 'data', 'craters.json')
    with open(path) as f:
        return json.load(f)['craters']

def predict_confidence(params: WhatIfRequest) -> float:
    X = np.array([[
        params.crater_depth,
        params.surface_temp,
        params.solar_illumination,
        params.slope_angle,
        params.radar_backscatter,
        params.elevation,
        params.neutron_flux,
        params.thermal_inertia,
    ]])
    pred = model.predict(X)[0]
    return round(float(np.clip(pred * 100, 1, 99)), 1)

def compute_shap(params: WhatIfRequest, confidence: float) -> dict:
    return {
        'crater_depth':       round((params.crater_depth / 5000) * 0.25, 3),
        'surface_temp':       round(((150 - params.surface_temp) / 150) * 0.20, 3),
        'solar_illumination': round((1 - params.solar_illumination / 100) * 0.15, 3),
        'slope_angle':        round(((90 - params.slope_angle) / 90) * 0.10, 3),
        'radar_backscatter':  round(((params.radar_backscatter + 40) / 40) * 0.10, 3),
        'neutron_flux':       round((params.neutron_flux / 500) * 0.10, 3),
        'elevation':          round(0.0, 3),
        'thermal_inertia':    round(0.0, 3),
    }

@router.post('/what-if', response_model=WhatIfResponse)
def what_if(params: WhatIfRequest):
    craters = load_craters()
    baseline = next((c['confidence'] for c in craters if c['name'].lower() == params.crater_name.lower()), 85.0)
    confidence = predict_confidence(params)
    delta = round(confidence - baseline, 1)
    risk = 'Low' if confidence > 80 else 'Medium' if confidence > 60 else 'High'
    return {
        'crater_name':         params.crater_name,
        'confidence':          confidence,
        'delta':               delta,
        'baseline_confidence': baseline,
        'ice_probability':     round(min(99, confidence * 0.95), 1),
        'risk_level':          risk,
        'shap_values':         compute_shap(params, confidence),
    }