# Predicción de Ventas con Series de Tiempo

Proyecto de Machine Learning enfocado en el análisis y predicción de ventas utilizando técnicas de series temporales y modelos de forecasting.

## 📋 Descripción

Este proyecto implementa modelos de series de tiempo para predecir ventas futuras basándose en datos históricos. Utiliza técnicas avanzadas de análisis temporal, descomposición de tendencias, estacionalidad y predicción mediante diversos algoritmos de forecasting.

## 🎯 Objetivos

- Analizar patrones históricos de ventas
- Identificar tendencias y estacionalidad en los datos
- Desarrollar modelos predictivos precisos
- Generar pronósticos de ventas a corto y mediano plazo
- Proporcionar insights accionables para la toma de decisiones

## 🚀 Características

- **Análisis Exploratorio de Datos (EDA)** temporal
- **Visualización** de tendencias y patrones estacionales
- **Descomposición** de series temporales (tendencia, estacionalidad, residuos)
- **Modelos de Predicción**:
  - ARIMA (AutoRegressive Integrated Moving Average)
  - SARIMA (Seasonal ARIMA)
  - Prophet (Facebook)
  - Suavizado Exponencial
  - Modelos de Machine Learning (XGBoost, Random Forest)
- **Validación** con métricas temporales
- **Forecasting** de ventas futuras

## 📁 Estructura del Proyecto

```
Series-Tiempo-Prediccion-Ventas-Danny/
│
├── src/
│   ├── app.py              # Script principal del proyecto
│   ├── explore.ipynb       # Notebook para exploración de datos
│   └── utils.py            # Funciones auxiliares y utilidades
│
├── data/
│   ├── raw/                # Datos de ventas sin procesar
│   ├── interim/            # Datos en proceso de transformación
│   └── processed/          # Datos preparados para modelado
│
├── models/                 # Modelos entrenados guardados
│
├── .devcontainer/          # Configuración para desarrollo
├── .vscode/                # Configuración de VS Code
├── requirements.txt        # Dependencias del proyecto
└── README.md              # Este archivo
```

## 🔧 Instalación

### Opción 1: GitHub Codespaces (Recomendado)

1. Abre el repositorio en GitHub Codespaces
2. El entorno se configurará automáticamente
3. Todas las dependencias se instalarán de forma automática
4. Variables de entorno en `.env` se configuran automáticamente
5. ¡Comienza a trabajar inmediatamente!

### Opción 2: Instalación Local

**Requisitos Previos**
- Python 3.11 o superior
- pip (gestor de paquetes)
- Git

**Pasos de Instalación**

1. Clona el repositorio:
```bash
git clone https://github.com/DannyAIX/Series-Tiempo-Prediccion-Ventas-Danny.git
cd Series-Tiempo-Prediccion-Ventas-Danny
```

2. Crea un entorno virtual (recomendado):
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. Instala las dependencias:
```bash
pip install -r requirements.txt
```

4. Configura las variables de entorno:
```bash
cp .env.example .env
# Edita .env con tus configuraciones
```

## 💻 Uso

### Ejecutar el Análisis Completo

```bash
python src/app.py
```

### Exploración Interactiva

Utiliza Jupyter Notebook para análisis exploratorio:

```bash
jupyter notebook src/explore.ipynb
```

### Flujo de Trabajo

1. **Preparación de Datos**
   - Coloca los datos de ventas en `data/raw/`
   - Formato recomendado: CSV con columnas de fecha y ventas

2. **Exploración**
   - Abre `explore.ipynb`
   - Analiza tendencias, estacionalidad y patrones

3. **Preprocesamiento**
   - Limpieza de datos
   - Manejo de valores faltantes
   - Detección de outliers
   - Creación de features temporales

4. **Modelado**
   - Entrenamiento de modelos de series de tiempo
   - Validación temporal (train/test split)
   - Optimización de hiperparámetros

5. **Evaluación**
   - Métricas: RMSE, MAE, MAPE
   - Visualización de predicciones vs valores reales

6. **Predicción**
   - Generación de forecasts
   - Intervalos de confianza

## 📊 Modelos Implementados

### 1. ARIMA/SARIMA
Modelos clásicos de series temporales que capturan autocorrelación y estacionalidad.

```python
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Ejemplo de uso
model = SARIMAX(data, order=(1,1,1), seasonal_order=(1,1,1,12))
results = model.fit()
forecast = results.forecast(steps=30)
```

### 2. Prophet
Modelo robusto desarrollado por Facebook para series de tiempo con estacionalidad fuerte.

```python
from prophet import Prophet

# Ejemplo de uso
model = Prophet()
model.fit(df)
future = model.make_future_dataframe(periods=90)
forecast = model.predict(future)
```

### 3. Machine Learning
Modelos de ML adaptados para series temporales con feature engineering.

```python
from xgboost import XGBRegressor

# Ejemplo con features temporales
model = XGBRegressor()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

## 📈 Métricas de Evaluación

El proyecto utiliza las siguientes métricas para evaluar el rendimiento:

- **RMSE** (Root Mean Squared Error): Error cuadrático medio
- **MAE** (Mean Absolute Error): Error absoluto medio
- **MAPE** (Mean Absolute Percentage Error): Error porcentual absoluto medio
- **R²** (Coeficiente de Determinación): Bondad de ajuste

## 🛠️ Tecnologías Utilizadas

### Core
- **Python 3.11+**
- **pandas**: Manipulación de datos temporales
- **numpy**: Operaciones numéricas

### Visualización
- **matplotlib**: Gráficos básicos
- **seaborn**: Visualizaciones estadísticas
- **plotly**: Gráficos interactivos

### Machine Learning y Forecasting
- **statsmodels**: Modelos ARIMA/SARIMA
- **prophet**: Forecasting con Prophet
- **scikit-learn**: Preprocesamiento y validación
- **xgboost**: Gradient Boosting para series temporales

### Utilidades
- **jupyter**: Notebooks interactivos
- **SQLAlchemy**: Gestión de bases de datos

## 📝 Ejemplo de Código

```python
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from prophet import Prophet

# Cargar datos
df = pd.read_csv('data/raw/ventas.csv', parse_dates=['fecha'])
df.set_index('fecha', inplace=True)

# Análisis de estacionalidad
decomposition = seasonal_decompose(df['ventas'], model='multiplicative', period=12)
decomposition.plot()
plt.show()

# Modelo Prophet
df_prophet = df.reset_index()
df_prophet.columns = ['ds', 'y']

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False
)
model.fit(df_prophet)

# Predicción a 90 días
future = model.make_future_dataframe(periods=90)
forecast = model.predict(future)

# Visualización
model.plot(forecast)
model.plot_components(forecast)
plt.show()

# Métricas
from sklearn.metrics import mean_absolute_error, mean_squared_error

y_true = df_prophet['y'].values
y_pred = forecast['yhat'][:len(y_true)].values

mae = mean_absolute_error(y_true, y_pred)
rmse = mean_squared_error(y_true, y_pred, squared=False)
mape = (abs(y_true - y_pred) / y_true).mean() * 100

print(f'MAE: {mae:.2f}')
print(f'RMSE: {rmse:.2f}')
print(f'MAPE: {mape:.2f}%')
```

## 🎯 Casos de Uso

- **Retail**: Predicción de demanda de productos
- **E-commerce**: Planificación de inventario
- **Manufactura**: Forecasting de producción
- **Finanzas**: Predicción de ingresos
- **Supply Chain**: Optimización de cadena de suministro

## 📊 Visualizaciones Incluidas

- Gráficos de series temporales
- Descomposición (tendencia + estacionalidad + residuos)
- Autocorrelación (ACF) y autocorrelación parcial (PACF)
- Predicciones con intervalos de confianza
- Comparación de modelos
- Análisis de errores

## 🔍 Próximos Pasos

- [ ] Implementar modelos LSTM para forecasting
- [ ] Agregar detección automática de anomalías
- [ ] Incluir variables exógenas (festivos, promociones)
- [ ] Crear dashboard interactivo con Streamlit
- [ ] Implementar pipeline de MLOps
- [ ] Agregar backtesting automático
- [ ] Exportar predicciones a formatos empresariales

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Para cambios importantes:

1. Fork el proyecto
2. Crea una rama feature (`git checkout -b feature/NuevaCaracteristica`)
3. Commit tus cambios (`git commit -m 'Add: nueva característica'`)
4. Push a la rama (`git push origin feature/NuevaCaracteristica`)
5. Abre un Pull Request

## 📚 Referencias y Recursos

- [Statsmodels Documentation](https://www.statsmodels.org/)
- [Prophet Documentation](https://facebook.github.io/prophet/)
- [Time Series Analysis with Python](https://www.manning.com/books/time-series-forecasting-in-python-book)
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/)

## 📄 Licencia

Este proyecto está basado en el template de [4Geeks Academy](https://4geeksacademy.com) para el bootcamp de Data Science y Machine Learning.

## 👤 Autor

**DannyAIX**

- GitHub: [@DannyAIX](https://github.com/DannyAIX)
- Proyecto: [Series-Tiempo-Prediccion-Ventas-Danny](https://github.com/DannyAIX/Series-Tiempo-Prediccion-Ventas-Danny)

## 🙏 Agradecimientos

- [4Geeks Academy](https://4geeksacademy.com) por el template base y la formación
- Comunidad de Data Science
- Desarrolladores de statsmodels, Prophet y scikit-learn

---

⭐️ Si este proyecto te resultó útil, considera darle una estrella en GitHub

📊 **¿Necesitas predecir ventas?** Este proyecto es un excelente punto de partida para implementar forecasting en tu negocio.
