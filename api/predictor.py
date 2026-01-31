"""Lógica de carga del modelo y predicción"""
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional
from math import sin, cos, pi


class EnergyPredictor:
    """Wrapper del modelo LightGBM para predicción de consumo"""
    
    def __init__(self, model_dir: str = "modelo"):
        """
        Inicializa el predictor cargando los artefactos del modelo
        
        Args:
            model_dir: Directorio donde están los archivos .pkl
        """
        self.model_dir = Path(model_dir)
        self.model = None
        self.feature_cols = None
        self.metadata = None
        self.mae = None
        self.umbral_alerta = None
        
        self._load_model()
        self._compute_threshold()
    
    def _load_model(self):
        """Carga modelo, feature_columns y metadata"""
        try:
            self.model = joblib.load(self.model_dir / "lightgbm_energy_model.pkl")
            self.feature_cols = joblib.load(self.model_dir / "feature_columns.pkl")
            self.metadata = joblib.load(self.model_dir / "model_metadata.pkl")
            print(f"[OK] Modelo cargado: {self.metadata.get('model', 'LightGBM')}")
            print(f"[OK] Features esperadas: {len(self.feature_cols)}")
        except Exception as e:
            raise RuntimeError(f"Error cargando modelo: {e}")
    
    def _compute_threshold(self):
        """Calcula umbral de alerta basado en MAE del modelo"""
        self.mae = self.metadata.get("mae") or self.metadata.get("MAE")
        MULT_MAE = 2.0  # Multiplicador para umbral (ajustable)
        
        if self.mae is not None:
            self.umbral_alerta = MULT_MAE * float(self.mae)
            print(f"[OK] Umbral de alerta: {self.umbral_alerta:.4f} kWh (= {MULT_MAE} x MAE)")
        else:
            self.umbral_alerta = 0.5  # Umbral fijo por defecto
            print(f"[WARN] Umbral de alerta: {self.umbral_alerta:.4f} kWh (fijo, no hay MAE)")
    
    def predict(self, features: Dict[str, float]) -> float:
        """
        Predice consumo esperado dado un diccionario de features
        
        Args:
            features: Diccionario con todas las features requeridas
            
        Returns:
            float: Consumo esperado en kWh
        """
        # Crear DataFrame con las features en el orden correcto
        df = pd.DataFrame([features])
        df = df[self.feature_cols]
        
        # Predicción
        pred = self.model.predict(df)
        return float(pred[0])
    
    def build_features_from_row(
        self,
        excel_row: dict,
        historical_consumption: pd.Series,
        site_metadata: dict
    ) -> dict:
        """
        Construye features para el modelo (TODAS las que el modelo espera)
        Compatible con el modelo entrenado en el CSV original
        
        Args:
            excel_row: dict con timestamp, es_festivo, es_semana_parciales, es_semana_finales
            historical_consumption: Serie temporal con consumo histórico (>=168 horas)
            site_metadata: dict con todos los datos de la sede
            
        Returns:
            dict: Features completas listas para el modelo
        """
        ts = pd.to_datetime(excel_row["timestamp"])
        
        # Variables temporales (nombres EN ESPAÑOL como en el CSV)
        hora = ts.hour
        dia_semana = ts.dayofweek
        mes = ts.month
        trimestre = (mes - 1) // 3 + 1
        ano = ts.year
        
        # Encoding cíclico de hora
        hour_sin = sin(2 * pi * hora / 24)
        hour_cos = cos(2 * pi * hora / 24)
        
        # Encoding cíclico de día de semana
        day_of_week = dia_semana
        dow_sin = sin(2 * pi * dia_semana / 7)
        dow_cos = cos(2 * pi * dia_semana / 7)
        
        # Lags
        lag_1h = historical_consumption.iloc[-1]
        lag_24h = historical_consumption.iloc[-24]
        lag_168h = historical_consumption.iloc[-168]
        
        # Rolling
        rolling_mean_24h = historical_consumption.iloc[-24:].mean()
        rolling_std_24h = historical_consumption.iloc[-24:].std()
        
        # Si std es NaN (consumo constante), poner 0
        if pd.isna(rolling_std_24h):
            rolling_std_24h = 0.0
        
        # Flags calendario
        es_fin_semana = int(dia_semana >= 5)
        es_festivo = int(self._to_bool(excel_row.get("es_festivo", False)))
        es_semana_parciales = int(self._to_bool(excel_row.get("es_semana_parciales", False)))
        es_semana_finales = int(self._to_bool(excel_row.get("es_semana_finales", False)))
        
        # Determinar período académico (inferir de los flags)
        periodo_semestre_1 = 0
        periodo_semestre_2 = 0
        periodo_vacaciones = 0
        periodo_vacaciones_fin = 0
        periodo_vacaciones_mitad = 0
        
        if es_semana_parciales or es_semana_finales:
            # Si hay parciales o finales, es semestre
            if mes <= 6:
                periodo_semestre_1 = 1
            else:
                periodo_semestre_2 = 1
        elif es_festivo or es_fin_semana:
            # Si es festivo/fin de semana, puede ser vacaciones
            if mes in [1, 7, 12]:
                periodo_vacaciones_fin = 1
            elif mes in [6, 10]:
                periodo_vacaciones_mitad = 1
            else:
                periodo_vacaciones = 1
        else:
            # Default: semestre según mes
            if mes <= 6:
                periodo_semestre_1 = 1
            else:
                periodo_semestre_2 = 1
        
        # One-hot encoding de sedes
        sede_id = site_metadata["sede_id"]
        sede_uptc_chi = 1 if sede_id == "uptc_chi" else 0
        sede_uptc_dui = 1 if sede_id == "uptc_dui" else 0
        sede_uptc_sog = 1 if sede_id == "uptc_sog" else 0
        sede_uptc_tun = 1 if sede_id == "uptc_tun" else 0
        
        # Construir dict con TODAS las features
        # Inicializar con 0 todas las posibles columnas
        features = {col: 0 for col in self.feature_cols}
        
        # Actualizar con los valores calculados
        features.update({
            # Temporales en español
            "hora": hora,
            "dia_semana": dia_semana,
            "mes": mes,
            "trimestre": trimestre,
            "ano": ano,
            
            # Encoding cíclico
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "day_of_week": day_of_week,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            
            # Lags y rolling
            "lag_1h": lag_1h,
            "lag_24h": lag_24h,
            "lag_168h": lag_168h,
            "rolling_mean_24h": rolling_mean_24h,
            "rolling_std_24h": rolling_std_24h,
            
            # Características de la sede
            "area_m2": site_metadata["area_m2"],
            "num_estudiantes": site_metadata["num_estudiantes"],
            "num_empleados": site_metadata["num_empleados"],
            "num_edificios": site_metadata["num_edificios"],
            "tiene_residencias": site_metadata.get("tiene_residencias", 0),
            "tiene_laboratorios_pesados": site_metadata.get("tiene_laboratorios_pesados", 0),
            "altitud_msnm": site_metadata.get("altitud_msnm", 2600),
            "temp_promedio_c": site_metadata.get("temp_promedio_c", 14),
            
            # Porcentajes de sectores
            "pct_comedores": site_metadata.get("pct_comedores", 0.1),
            "pct_salones": site_metadata.get("pct_salones", 0.25),
            "pct_laboratorios": site_metadata.get("pct_laboratorios", 0.3),
            "pct_auditorios": site_metadata.get("pct_auditorios", 0.08),
            "pct_oficinas": site_metadata["pct_oficinas"],
            
            # Flags calendario
            "es_fin_semana": es_fin_semana,
            "es_festivo": es_festivo,
            "es_semana_parciales": es_semana_parciales,
            "es_semana_finales": es_semana_finales,
            
            # One-hot periodo académico
            "periodo_semestre_1": periodo_semestre_1,
            "periodo_semestre_2": periodo_semestre_2,
            "periodo_vacaciones": periodo_vacaciones,
            "periodo_vacaciones_fin": periodo_vacaciones_fin,
            "periodo_vacaciones_mitad": periodo_vacaciones_mitad,
            
            # One-hot sedes
            "sede_uptc_chi": sede_uptc_chi,
            "sede_uptc_dui": sede_uptc_dui,
            "sede_uptc_sog": sede_uptc_sog,
            "sede_uptc_tun": sede_uptc_tun,
        })
        
        return features
    
    @staticmethod
    def _to_bool(x) -> bool:
        """Convierte 'false'/'true' del CSV a bool"""
        if isinstance(x, bool):
            return x
        if isinstance(x, str):
            return x.strip().lower() == "true"
        return bool(x)
    
    def is_anomaly(self, real_kwh: float, expected_kwh: float) -> bool:
        """Determina si hay anomalía basado en el umbral"""
        error_abs = abs(real_kwh - expected_kwh)
        return error_abs > self.umbral_alerta
    
    def get_site_metadata(self, sede_id: str) -> dict:
        """
        Retorna metadata COMPLETA de una sede (basado en CSV original)
        (En producción esto vendría de una base de datos)
        """
        # Metadata completa por sede (basado en el CSV df_general_1.csv)
        metadata_map = {
            "uptc_tun": {
                "sede_id": "uptc_tun",
                "area_m2": 85000,
                "num_estudiantes": 18000,
                "num_empleados": 1200,
                "num_edificios": 25,
                "tiene_residencias": 1,  # true
                "tiene_laboratorios_pesados": 1,  # true
                "altitud_msnm": 2820,
                "temp_promedio_c": 13,
                "pct_comedores": 0.12,
                "pct_salones": 0.25,
                "pct_laboratorios": 0.30,
                "pct_auditorios": 0.08,
                "pct_oficinas": 0.25
            },
            "uptc_dui": {
                "sede_id": "uptc_dui",
                "area_m2": 35000,
                "num_estudiantes": 5500,
                "num_empleados": 350,
                "num_edificios": 12,
                "tiene_residencias": 0,  # false
                "tiene_laboratorios_pesados": 1,  # true
                "altitud_msnm": 2530,
                "temp_promedio_c": 15,
                "pct_comedores": 0.10,
                "pct_salones": 0.28,
                "pct_laboratorios": 0.32,
                "pct_auditorios": 0.07,
                "pct_oficinas": 0.23
            },
            "uptc_sog": {
                "sede_id": "uptc_sog",
                "area_m2": 40000,
                "num_estudiantes": 6000,
                "num_empleados": 400,
                "num_edificios": 14,
                "tiene_residencias": 0,  # false
                "tiene_laboratorios_pesados": 1,  # true
                "altitud_msnm": 2570,
                "temp_promedio_c": 14,
                "pct_comedores": 0.10,
                "pct_salones": 0.26,
                "pct_laboratorios": 0.35,
                "pct_auditorios": 0.06,
                "pct_oficinas": 0.23
            },
            "uptc_chi": {
                "sede_id": "uptc_chi",
                "area_m2": 15000,
                "num_estudiantes": 2000,
                "num_empleados": 150,
                "num_edificios": 5,
                "tiene_residencias": 0,  # false
                "tiene_laboratorios_pesados": 0,  # false
                "altitud_msnm": 2580,
                "temp_promedio_c": 14,
                "pct_comedores": 0.08,
                "pct_salones": 0.35,
                "pct_laboratorios": 0.20,
                "pct_auditorios": 0.10,
                "pct_oficinas": 0.27
            }
        }
        
        if sede_id not in metadata_map:
            raise ValueError(f"sede_id desconocido: {sede_id}")
        
        return metadata_map[sede_id]
    
    def get_info(self) -> dict:
        """Retorna información del modelo cargado"""
        return {
            "model_type": self.metadata.get("model", "LightGBM"),
            "features_count": len(self.feature_cols),
            "mae": self.mae,
            "umbral_alerta": self.umbral_alerta,
            "metadata": self.metadata
        }
