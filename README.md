# 🚀 API de Predicción de Consumo Energético - EcoCampus UPTC

API REST para consumir el modelo de Machine Learning que predice el consumo energético en oficinas de la UPTC, con funcionalidad de simulación hora a hora para detectar anomalías.

---

## 📋 Tabla de Contenidos

- [Recursos del Proyecto](#-recursos-del-proyecto)
- [Instalación](#-instalación)
- [Ejecución](#️-ejecución)
- [Endpoints](#-endpoints)
- [Integración con Frontend](#-integración-con-frontend)
- [Documentación Técnica del Modelo](#-documentación-técnica-del-modelo-de-machine-learning)
- [FAQ](#-faq)

---

## 📂 Recursos del Proyecto

En la raíz del repositorio se encuentran los archivos fuente del análisis:

- **Notebook:** [`Hakathon.ipynb`](./Hakathon.ipynb) (Modelado y experimentos).
- **Dataset:** [`df_general_1.csv`](./df_general_1.csv) (Datos históricos).

---

## 📦 Instalación

```bash
# 1. Crear entorno virtual (recomendado)
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Verificar instalación
python examples/quick_test.py
```

Si el test pasa ✅, estás listo para ejecutar la API.

---

## ▶️ Ejecución

```bash
python run_api.py
```

La API estará disponible en: **http://localhost:8000**

### Documentación Interactiva

- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

---

## 🔌 Endpoints

Esta API expone los siguientes endpoints, diseñados específicamente para su uso en el frontend:

| Endpoint                  | Método | Uso en Frontend                                                                                                                                |
| :------------------------ | :----- | :--------------------------------------------------------------------------------------------------------------------------------------------- |
| `/simulation/consumption` | `GET`  | **Principal.** Obtiene datos históricos y predicciones para graficar el consumo y las anomalías en el dashboard principal.                     |
| `/simulation/sedes`       | `GET`  | **Selectores.** Obtiene la lista dinámica de sedes disponibles para llenar los dropdowns de selección de campus.                               |
| `/health`                 | `GET`  | **Monitoreo.** Permite verificar si el modelo ML está cargado y operativo. Útil para mostrar estados del sistema.                              |
| `/predict/excel`          | `POST` | **Avanzado.** Permite enviar datos crudos (tipo Excel) para obtener una predicción puntual. Útil para herramientas de back-office o debugging. |

---

## 🔄 Integración con Frontend

### Ejemplo en TypeScript (energyService.ts):

```typescript
export const getConsumptionChartDataFromAPI = async (
  campusId: string,
  year: number = 2025,
  days: number = 14,
): Promise<ApiResponse<EnergyChartData>> => {
  const sedeIdMap: Record<string, string> = {
    tunja: "uptc_tun",
    duitama: "uptc_dui",
    sogamoso: "uptc_sog",
    chiquinquira: "uptc_chi",
  };

  const sedeId = sedeIdMap[campusId] || "uptc_tun";

  const response = await fetch(
    `http://localhost:8000/simulation/consumption?sede_id=${sedeId}&year=${year}&days=${days}`,
  );
  return await response.json();
};
```

---

## ❓ FAQ

### ¿De dónde saco el `historical_consumption`?

El array son las **últimas 168 horas de consumo** antes del momento que quieres predecir.

### ¿Por qué la simulación empieza desde el día 8?

Porque necesita 168 horas (7 días) de histórico previo para calcular lags y promedios móviles.

### ¿Cómo cambio el umbral de alerta?

Edita `MULT_MAE` en `api/predictor.py` (línea 35). Por defecto es 2× el MAE del modelo.

### ¿Puedo cambiar el año simulado?

Sí, usa el parámetro `year`. Asegúrate de que el CSV tenga datos de ese año.

### ¿Qué pasa si no hay datos?

La API devuelve error 404: "No hay datos para sede X en año Y".

---

# � Documentación Técnica del Modelo de Machine Learning

Este documento describe en detalle el modelo de predicción de consumo energético utilizado en la API EcoCampus UPTC.

## 📊 Descripción General

El modelo es un regresor basado en **LightGBM** (Light Gradient Boosting Machine), diseñado para predecir el consumo energético (kWh) en oficinas de la universidad con una resolución horaria.

- **Tipo de Modelo:** `LGBMRegressor`
- **Variable Objetivo (Target):** `energia_oficinas_kwh`
- **Métrica de Error Principal:** MAE (Mean Absolute Error)
- **Librería:** `lightgbm`, `scikit-learn` para preprocessing

## 🛠 Feature Engineering (Ingeniería de Características)

El modelo utiliza aproximadamente **50 variables** (features) generadas automáticamente a partir del timestamp y el consumo histórico reciente.

### 1. Variables Temporales

Se extraen directamente del timestamp para capturar estacionalidad:

- `hora` (0-23)
- `dia_semana` (0=Lunes, 6=Domingo)
- `mes` (1-12)
- `trimestre` (1-4)
- `ano`

### 2. Encoding Cíclico (Cyclical Features)

Para que el modelo entienda la continuidad del tiempo (ej. las 23:00 está cerca de las 00:00), se transforman la hora y el día usando seno y coseno:

- `hour_sin`, `hour_cos`
- `dow_sin` (Day of Week), `dow_cos`

### 3. Variables de Rezagos (Lags)

Valores de consumo pasado utilizados para predecir el futuro (Autoregressive features):

- `lag_1h`: Consumo hace 1 hora (muy correlacionado).
- `lag_24h`: Consumo a la misma hora del día anterior.
- `lag_168h`: Consumo a la misma hora de la semana anterior (patrón semanal).

### 4. Ventanas Móviles (Rolling Statistics)

Estadísticas agregadas de las últimas 24 horas:

- `rolling_mean_24h`: Promedio de consumo del último día.
- `rolling_std_24h`: Variabilidad (desviación estándar) del último día.

### 5. Metadatos de la Sede (Contexto)

Datos estáticos pero cruciales que diferencian una sede de otra. Se inyectan automáticamente según el `sede_id`:

- `area_m2`: Área construida.
- `num_estudiantes`, `num_empleados`: Población universitaria.
- `num_edificios`.
- `altitud_msnm`, `temp_promedio_c`: Clima base.
- `pct_oficinas`, `pct_laboratorios`, etc.: Distribución de uso del espacio.
- Booleans: `tiene_residencias`, `tiene_laboratorios_pesados`.

### 6. Variables de Calendario y Eventos

Flags binarios (0/1) que afectan drásticamente el consumo:

- `es_fin_semana`: Sábado o Domingo (consumo bajo).
- `es_festivo`: Días feriados (consumo bajo).
- `es_semana_parciales`, `es_semana_finales`: Semanas de alta carga académica.
- `periodo_semestre_1/2`: Semestre académico activo.
- `periodo_vacaciones`: Vacaciones intersemestrales o de fin de año.

### 7. One-Hot Encoding de Sedes

Identificadores únicos para ayudar al modelo a aprender sesgos específicos de cada campus:

- `sede_uptc_tun`, `sede_uptc_dui`, `sede_uptc_sog`, `sede_uptc_chi`.

## ⚙️ Funcionamiento de la Predicción

1. **Entrada:** La API recibe un JSON con:
   - `timestamp` objetivo.
   - `historical_consumption` (array de floats, mínimo 168 valores).
   - Flags opcionales (`es_festivo`, etc.).

2. **Procesamiento (`api/predictor.py`):**
   - Se calcula el `lag` y `rolling` usando el array histórico.
   - Se infieren variables temporales y cíclicas del timestamp.
   - Se obtienen metadatos de la sede (`uptc_tun`, etc.).
   - Se construye un vector de ~50 características.

3. **Inferencia:**
   - Se pasa el vector al modelo `lightgbm_energy_model.pkl`.
   - El modelo devuelve el consumo estimado en kWh.

4. **Detección de Anomalías:**
   - Se compara `|Valor_Real - Valor_Predicho|`.
   - Si la diferencia supera el `umbral_alerta` (por defecto 2x MAE), se marca como anomalía.

## 📉 Métricas de Desempeño

El desempeño se evalúa con el **MAE (Error Absoluto Medio)**, que es fácil de interpretar (está en las mismas unidades, kWh).

Para consultar las métricas actuales del modelo cargado, usa el endpoint:

```http
GET /health
```

Esto retornará el MAE específico del entrenamiento actual y el umbral de alerta configurado.

## 🔄 Reentrenamiento

Para reentrenar el modelo con nuevos datos:

1. Agrega los nuevos registros al CSV histórico (`df_general_1.csv` o nuevo archivo).
2. Ejecuta el script de entrenamiento (si está disponible en el repositorio, usualmente `train_model.py` o un notebook adjunto).
3. Los nuevos archivos `.pkl` se guardarán en la carpeta `modelo/`.
4. Reinicia la API para cargar la nueva versión.
