from pydantic import BaseModel

class WhatIfRequest(BaseModel):
    crater_name: str
    crater_depth: float
    surface_temp: float
    solar_illumination: float
    slope_angle: float
    radar_backscatter: float
    elevation: float
    neutron_flux: float
    thermal_inertia: float

class WhatIfResponse(BaseModel):
    crater_name: str
    confidence: float
    delta: float
    baseline_confidence: float
    ice_probability: float
    risk_level: str
    shap_values: dict