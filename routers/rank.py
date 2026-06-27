from fastapi import APIRouter, Query
from schemas.crater import RankResponse
import json, os

router = APIRouter()

def load_craters():
    path = os.path.join(os.path.dirname(__file__), '..', 'data', 'craters.json')
    with open(path) as f:
        return json.load(f)['craters']

@router.get('/rank', response_model=RankResponse)
def rank_craters(sort_by: str = Query('confidence', enum=['confidence', 'depth', 'ice_volume', 'neutron_flux'])):
    craters = load_craters()
    ranked = sorted(craters, key=lambda c: c[sort_by], reverse=True)
    return {'ranked': ranked, 'total': len(ranked)}