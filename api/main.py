"""API FastAPI para predicción de consumo energético - UPTC"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from typing import Optional

from .predictor import EnergyPredictor
from .simulator import EnergySimulator
from .schemas import (
    PredictRequest,
    PredictResponse,
    PredictExcelRequest,
    SimulationResponse,
    HealthResponse,
    ErrorResponse
)

# Inicializar FastAPI
app = FastAPI(
    title="EcoCampus Energy Prediction API",
    description="API para predicción de consumo energético en oficinas - UPTC Boyacá",
    version="1.0.0"
)

# CORS (permitir llamadas desde el frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción: especificar dominios permitidos
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inicializar predictor y simulador (se cargan una vez al inicio)
try:
    predictor = EnergyPredictor(model_dir="modelo")
    simulator = EnergySimulator(csv_path="df_general_1.csv")
    print("[OK] API inicializada correctamente")
except Exception as e:
    print(f"[ERROR] Error inicializando API: {e}")
    predictor = None
    simulator = None


# ============================================
# ENDPOINTS
# ============================================

@app.get("/", tags=["Info"])
async def root():
    """Endpoint raíz - información básica"""
    return {
        "message": "EcoCampus Energy Prediction API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
async def health_check():
    """Health check - verifica que el modelo esté cargado"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    info = predictor.get_info()
    
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_type=info["model_type"],
        features_count=info["features_count"],
        mae=info["mae"],
        umbral_alerta=info["umbral_alerta"]
    )


@app.post("/predict/excel", response_model=PredictResponse, tags=["Predicción"])
async def predict_from_excel(request: PredictExcelRequest):
    """
    🎯 **ENDPOINT PRINCIPAL PARA PREDICCIÓN SIMPLE**
    
    Predice consumo esperado recibiendo datos tipo Excel (simplificado).
    La API construye automáticamente todas las features necesarias.
    
    **Lo que necesitas enviar:**
    - `timestamp`: Momento a predecir (ej: "2025-01-15T14:00:00")
    - `sede_id`: Sede (uptc_tun, uptc_dui, uptc_sog, uptc_chi)
    - `es_festivo`, `es_semana_parciales`, `es_semana_finales`: flags
    - `historical_consumption`: Array con las últimas 168 horas de consumo (mínimo)
    
    **Lo que devuelve:**
    - `expected_kwh`: Consumo predicho en kWh
    
    **Ejemplo:**
    ```json
    {
      "timestamp": "2025-01-15T14:00:00",
      "sede_id": "uptc_tun",
      "es_festivo": false,
      "es_semana_parciales": false,
      "es_semana_finales": true,
      "historical_consumption": [2.1, 2.3, 2.2, ..., 2.4]  // 168+ valores
    }
    ```
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    try:
        # Validar sede_id
        valid_sedes = ["uptc_tun", "uptc_dui", "uptc_sog", "uptc_chi"]
        if request.sede_id not in valid_sedes:
            raise HTTPException(
                status_code=400,
                detail=f"sede_id inválido. Opciones: {', '.join(valid_sedes)}"
            )
        
        # Validar longitud del histórico
        if len(request.historical_consumption) < 168:
            raise HTTPException(
                status_code=400,
                detail=f"historical_consumption debe tener al menos 168 valores. Recibidos: {len(request.historical_consumption)}"
            )
        
        # Construir excel_row
        excel_row = {
            "timestamp": request.timestamp,
            "es_festivo": request.es_festivo,
            "es_semana_parciales": request.es_semana_parciales,
            "es_semana_finales": request.es_semana_finales
        }
        
        # Obtener metadata de la sede
        site_metadata = predictor.get_site_metadata(request.sede_id)
        
        # Convertir histórico a pandas Series
        import pandas as pd
        historical_series = pd.Series(request.historical_consumption)
        
        # Construir features automáticamente
        features = predictor.build_features_from_row(
            excel_row,
            historical_series,
            site_metadata
        )
        
        # Predecir
        expected_kwh = predictor.predict(features)
        
        return PredictResponse(
            expected_kwh=round(expected_kwh, 4),
            timestamp=datetime.now().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error en predicción: {str(e)}"
        )


@app.post("/predict", response_model=PredictResponse, tags=["Predicción"])
async def predict(request: PredictRequest):
    """
    ⚠️ **ENDPOINT AVANZADO** (solo para casos especiales)
    
    Predice consumo esperado dado un conjunto de features YA CONSTRUIDAS.
    
    **Recomendación:** Usa `/predict/excel` en su lugar, es más simple.
    
    Este endpoint requiere que envíes todas las features manualmente:
    hour, dayofweek, month, hour_sin, hour_cos, lag_1h, lag_24h, lag_168h,
    rolling_mean_24h, rolling_std_24h, area_m2, num_estudiantes, etc.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    try:
        # Convertir request a dict
        features = request.model_dump()
        
        # Predecir
        expected_kwh = predictor.predict(features)
        
        return PredictResponse(
            expected_kwh=round(expected_kwh, 4),
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error en predicción: {str(e)}"
        )


@app.get("/simulation/consumption", tags=["Simulacion"])
async def simulate_consumption(
    sede_id: str = Query(
        ...,
        description="ID de la sede (uptc_tun, uptc_dui, uptc_sog, uptc_chi)"
    ),
    year: int = Query(
        2025,
        description="Ano a simular"
    ),
    days: int = Query(
        14,
        ge=1,
        le=365,
        description="Cantidad de dias a simular (max 365)"
    )
):
    """
    Simula consumo real vs predicho para un periodo
    
    - Lee datos del CSV (ano especificado)
    - Para cada hora: construye features, predice, compara con real
    - Detecta anomalias (real vs predicho > umbral)
    - Devuelve series temporal compatible con el frontend
    
    **Sedes disponibles:**
    - uptc_tun: Tunja
    - uptc_dui: Duitama
    - uptc_sog: Sogamoso
    - uptc_chi: Chiquinquirá
    """
    if predictor is None or simulator is None:
        raise HTTPException(status_code=503, detail="Servicio no disponible")
    
    # Validar sede_id
    valid_sedes = ["uptc_tun", "uptc_dui", "uptc_sog", "uptc_chi"]
    sede_names = {"uptc_tun": "Tunja", "uptc_dui": "Duitama", "uptc_sog": "Sogamoso", "uptc_chi": "Chiquinquira"}
    
    if sede_id not in valid_sedes:
        raise HTTPException(
            status_code=400,
            detail=f"sede_id invalido. Opciones: {', '.join(valid_sedes)}"
        )
    
    # Log de la peticion
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n{'='*70}")
    print(f"[GET] /simulation/consumption")
    print(f"   Fecha/Hora: {timestamp}")
    print(f"   Sede: {sede_id} -> {sede_names.get(sede_id, sede_id)}")
    print(f"   Ano: {year}")
    print(f"   Dias solicitados: {days} ({days * 24} horas)")
    print(f"{'='*70}")
    
    try:
        # Generar simulacion
        result = simulator.get_simulation_data(
            predictor=predictor,
            sede_id=sede_id,
            year=year,
            days=days
        )
        
        return SimulationResponse(**result)
    
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error en simulación: {str(e)}"
        )


@app.get("/simulation/sedes", tags=["Simulación"])
async def list_sedes():
    """Lista las sedes disponibles para simulación"""
    return {
        "sedes": [
            {
                "id": "uptc_tun",
                "nombre": "Tunja",
                "frontend_id": "tunja"
            },
            {
                "id": "uptc_dui",
                "nombre": "Duitama",
                "frontend_id": "duitama"
            },
            {
                "id": "uptc_sog",
                "nombre": "Sogamoso",
                "frontend_id": "sogamoso"
            },
            {
                "id": "uptc_chi",
                "nombre": "Chiquinquirá",
                "frontend_id": "chiquinquira"
            }
        ]
    }


# Manejo de errores global
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Manejo global de excepciones"""
    return ErrorResponse(
        success=False,
        error=str(exc),
        timestamp=datetime.now().isoformat()
    )
