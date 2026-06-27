from pydantic import BaseModel
from typing import Optional

class CraterBase(BaseModel):
    name: str
    confidence: float
    depth: float
    radius: float
    ice_volume: float
    surface_temp: float
    solar_illumination: float
    slope_angle: float
    radar_backscatter: float
    elevation: float
    neutron_flux: float
    thermal_inertia: float
    psr_status: str
    last_survey: str

class CraterResponse(CraterBase):
    shap_values: Optional[dict] = None

class RankResponse(BaseModel):
    ranked: list[CraterBase]
    total: int