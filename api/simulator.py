"""Lógica de simulación: CSV + modelo → series temporal"""
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional
from datetime import datetime


class EnergySimulator:
    """Simula consumo real vs predicho usando CSV y modelo"""
    
    def __init__(self, csv_path: str = "df_general_1.csv"):
        """
        Inicializa el simulador cargando el CSV
        
        Args:
            csv_path: Path al CSV con datos históricos
        """
        self.csv_path = Path(csv_path)
        self.df = None
        self._load_csv()
    
    def _load_csv(self):
        """Carga y prepara el CSV"""
        try:
            self.df = pd.read_csv(self.csv_path)
            self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])
            self.df = self.df.sort_values(["sede_id", "timestamp"]).reset_index(drop=True)
            print(f"[OK] CSV cargado: {len(self.df)} registros")
        except Exception as e:
            raise RuntimeError(f"Error cargando CSV: {e}")
    
    def get_simulation_data(
        self,
        predictor,
        sede_id: str,
        year: int = 2025,
        days: int = 14,
        min_historical_hours: int = 168
    ) -> dict:
        """
        Genera datos de simulación para un período
        
        Args:
            predictor: Instancia de EnergyPredictor
            sede_id: ID de la sede (uptc_tun, uptc_dui, uptc_sog, uptc_chi)
            year: Año a simular
            days: Cantidad de días a simular
            min_historical_hours: Mínimo de horas históricas necesarias
            
        Returns:
            dict compatible con EnergyChartData del frontend
        """
        # Filtrar por sede y año
        df_sede = self.df[
            (self.df["sede_id"] == sede_id) & 
            (self.df["timestamp"].dt.year == year)
        ].copy()
        
        if len(df_sede) == 0:
            raise ValueError(f"No hay datos para sede {sede_id} en año {year}")
        
        # Tomar los primeros 'days' días del año (para simular desde inicio)
        start_date = df_sede["timestamp"].min()
        end_date = start_date + pd.Timedelta(days=days)
        df_period = df_sede[df_sede["timestamp"] <= end_date].copy()
        
        if len(df_period) < min_historical_hours:
            raise ValueError(
                f"No hay suficientes horas para simular. "
                f"Se necesitan al menos {min_historical_hours}h, hay {len(df_period)}"
            )
        
        # Construir series temporales
        labels = []
        historical = []
        prediction = []
        anomalies = []
        reading_ids = []  # Para verificacion
        
        # Empezar despues de tener suficiente historico
        for i in range(min_historical_hours, len(df_period)):
            row = df_period.iloc[i]
            
            # Historico (168h anteriores de esta sede)
            hist_series = df_period.iloc[i-min_historical_hours:i]["energia_oficinas_kwh"]
            
            # Construir excel_row y site_metadata (COMPLETO con todas las columnas)
            excel_row = {
                "timestamp": str(row["timestamp"]),
                "es_festivo": row["es_festivo"],
                "es_semana_parciales": row["es_semana_parciales"],
                "es_semana_finales": row["es_semana_finales"]
            }
            
            # Site metadata completo (todas las columnas del CSV)
            site_metadata = {
                "sede_id": sede_id,
                "area_m2": float(row["area_m2"]),
                "num_estudiantes": int(row["num_estudiantes"]),
                "num_empleados": int(row["num_empleados"]),
                "num_edificios": int(row["num_edificios"]),
                "tiene_residencias": int(self._to_bool(row.get("tiene_residencias", False))),
                "tiene_laboratorios_pesados": int(self._to_bool(row.get("tiene_laboratorios_pesados", False))),
                "altitud_msnm": float(row.get("altitud_msnm", 2600)),
                "temp_promedio_c": float(row.get("temp_promedio_c", 14)),
                "pct_comedores": float(row.get("pct_comedores", 0.1)),
                "pct_salones": float(row.get("pct_salones", 0.25)),
                "pct_laboratorios": float(row.get("pct_laboratorios", 0.3)),
                "pct_auditorios": float(row.get("pct_auditorios", 0.08)),
                "pct_oficinas": float(row["pct_oficinas"])
            }
            
            # Construir features y predecir
            try:
                features = predictor.build_features_from_row(
                    excel_row,
                    hist_series,
                    site_metadata
                )
                expected = predictor.predict(features)
            except Exception as e:
                print(f"[WARN] Error en fila {i}: {e}")
                continue
            
            # Valor real
            real = float(row["energia_oficinas_kwh"])
            
            # Obtener reading_id directamente
            rid = int(row["reading_id"]) if "reading_id" in row.index else i
            
            # Agregar a series
            labels.append(self._format_label(row["timestamp"]))
            historical.append(real)
            prediction.append(expected)
            reading_ids.append(rid)
            
            # Detectar anomalia
            if predictor.is_anomaly(real, expected):
                anomalies.append(len(historical) - 1)
        
        # Calcular resumen
        summary = self._compute_summary(historical, prediction, anomalies)
        
        # Log para verificar reading_ids
        if reading_ids:
            print(f"[OK] reading_ids: primeros 5 = {reading_ids[:5]}, ultimos 5 = {reading_ids[-5:]}")
        
        # Mapeo de sede_id a nombre
        campus_names = {
            "uptc_tun": "Tunja",
            "uptc_dui": "Duitama",
            "uptc_sog": "Sogamoso",
            "uptc_chi": "Chiquinquirá"
        }
        
        return {
            "campusId": sede_id.replace("uptc_", ""),  # tun -> tunja en frontend
            "campusName": campus_names.get(sede_id, sede_id),
            "sector": "Oficinas",
            "period": {
                "start": str(start_date),
                "end": str(end_date),
                "days": days
            },
            "labels": labels,
            "historical": historical,
            "prediction": prediction,
            "anomalies": anomalies,
            "reading_ids": reading_ids,  # Para verificacion en consola
            "summary": summary
        }
    
    @staticmethod
    def _format_label(timestamp: pd.Timestamp) -> str:
        """Formatea timestamp para label del gráfico"""
        months = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
        hour = timestamp.hour
        day = timestamp.day
        month = months[timestamp.month - 1]
        
        # Solo mostrar label cada 12 horas para no saturar
        if hour == 0:
            return f"{day} {month}"
        elif hour == 12:
            return f"{day} {month} 12h"
        return ""
    
    @staticmethod
    def _to_bool(x) -> bool:
        """Convierte 'false'/'true' del CSV a bool"""
        if isinstance(x, bool):
            return x
        if isinstance(x, str):
            return x.strip().lower() == "true"
        return bool(x)
    
    @staticmethod
    def _compute_summary(
        historical: List[float],
        prediction: List[float],
        anomalies: List[int]
    ) -> dict:
        """Calcula resumen estadístico"""
        avg_hist = sum(historical) / len(historical) if historical else 0
        avg_pred = sum(prediction) / len(prediction) if prediction else 0
        
        trend = "stable"
        if avg_pred > avg_hist * 1.05:
            trend = "up"
        elif avg_pred < avg_hist * 0.95:
            trend = "down"
        
        return {
            "avgHistorical": round(avg_hist, 2),
            "avgPrediction": round(avg_pred, 2),
            "maxHistorical": round(max(historical) if historical else 0, 2),
            "minHistorical": round(min(historical) if historical else 0, 2),
            "totalAnomalies": len(anomalies),
            "trend": trend
        }
