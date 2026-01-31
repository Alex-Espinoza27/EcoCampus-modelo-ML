"""Schemas Pydantic para request/response de la API"""
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class PredictRequest(BaseModel):
    """Request para predicción con features ya construidas"""
    hour: int = Field(..., ge=0, le=23, description="Hora del día (0-23)")
    dayofweek: int = Field(..., ge=0, le=6, description="Día de la semana (0=Lun, 6=Dom)")
    month: int = Field(..., ge=1, le=12, description="Mes (1-12)")
    hour_sin: float = Field(..., description="Encoding cíclico hora (sin)")
    hour_cos: float = Field(..., description="Encoding cíclico hora (cos)")
    lag_1h: float = Field(..., description="Consumo hace 1 hora")
    lag_24h: float = Field(..., description="Consumo hace 24 horas")
    lag_168h: float = Field(..., description="Consumo hace 168 horas (1 semana)")
    rolling_mean_24h: float = Field(..., description="Media móvil 24h")
    rolling_std_24h: float = Field(..., description="Desviación estándar 24h")
    area_m2: float = Field(..., description="Área de la sede (m²)")
    num_estudiantes: int = Field(..., description="Número de estudiantes")
    num_empleados: int = Field(..., description="Número de empleados")
    num_edificios: int = Field(..., description="Número de edificios")
    pct_oficinas: float = Field(..., description="Porcentaje de oficinas")
    es_fin_semana: int = Field(..., ge=0, le=1, description="Es fin de semana (0/1)")
    es_festivo: int = Field(..., ge=0, le=1, description="Es festivo (0/1)")
    es_semana_parciales: int = Field(..., ge=0, le=1, description="Semana de parciales (0/1)")
    es_semana_finales: int = Field(..., ge=0, le=1, description="Semana de finales (0/1)")


class PredictResponse(BaseModel):
    """Response de predicción"""
    expected_kwh: float = Field(..., description="Consumo esperado en kWh")
    timestamp: str = Field(..., description="Timestamp de la predicción")


class SimulationSummary(BaseModel):
    """Resumen de la simulación"""
    avgHistorical: float
    avgPrediction: float
    maxHistorical: float
    minHistorical: float
    totalAnomalies: int
    trend: str  # 'up' | 'down' | 'stable'


class SimulationResponse(BaseModel):
    """Response de simulacion (compatible con frontend EnergyChartData)"""
    campusId: str
    campusName: str
    sector: str
    period: dict
    labels: List[str]
    historical: List[float]
    prediction: List[float]
    anomalies: List[int]
    reading_ids: Optional[List[int]] = None  # Para verificacion en consola
    summary: SimulationSummary


class HealthResponse(BaseModel):
    """Response de health check"""
    status: str
    model_loaded: bool
    model_type: Optional[str] = None
    features_count: Optional[int] = None
    mae: Optional[float] = None
    umbral_alerta: Optional[float] = None


class PredictExcelRequest(BaseModel):
    """Request simplificado tipo Excel para predicción"""
    timestamp: str = Field(..., description="Timestamp del momento a predecir (ISO format)")
    sede_id: str = Field(..., description="ID de la sede (uptc_tun, uptc_dui, uptc_sog, uptc_chi)")
    
    # Flags del calendario
    es_festivo: bool = Field(False, description="Es festivo")
    es_semana_parciales: bool = Field(False, description="Es semana de parciales")
    es_semana_finales: bool = Field(False, description="Es semana de finales")
    
    # Histórico de consumo (mínimo 168 valores)
    historical_consumption: List[float] = Field(
        ..., 
        description="Consumo histórico en kWh (mínimo 168 horas, orden cronológico)",
        min_length=168
    )


class ErrorResponse(BaseModel):
    """Response de error estándar"""
    success: bool = False
    error: str
    detail: Optional[str] = None
    timestamp: str
