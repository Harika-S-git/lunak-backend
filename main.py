from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import crater, rank, whatif

app = FastAPI(title='LUNAK API', version='1.0.0')

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(crater.router, prefix='/api')
app.include_router(rank.router, prefix='/api')
app.include_router(whatif.router, prefix='/api')

@app.get('/')
def root():
    return {'status': 'ok', 'message': 'LUNAK Lunar Intelligence API'}