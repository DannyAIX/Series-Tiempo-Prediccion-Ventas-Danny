# CRISP-DM CRISP-DM significa Cross Industry Standard Process for Data Mining, y es el estándar más usado en la industria 
# para desarrollar proyectos de anális
# Series de tiempo - ARIMA

#Queremos establecer el almacén de nuestra empresa en otra localización y necesitamos estimar el ritmo de las ventas, 
# que desde la creación de la empresa ha ido en aumento, para los próximos meses, a fin de proveer el espacio que necesitaremos.


# Paso 1: Obtener Datos de CSV

import pandas as pd

#total_data = pd.read_csv("/workspaces/machinelearning/data/raw/airbnb2019.csv")  # pasar la data a un data fram

# si la voy a traer de la pagina
total_data = pd.read_csv("https://breathecode.herokuapp.com/asset/internal-link?id=2546&path=sales.csv",sep=',')
total_data.to_csv("/workspaces/Series-Tiempo-Prediccion-Ventas-Danny/data/raw/total_data.csv", sep=';', index = False)

#Paso 2 Entender o explorar la data
print(total_data.head()) #ver rapidamente si cargo la info

print(total_data.shape)  # 2 columnas o variables y 366 filas o cantidad de registros
print(total_data.columns) # ver las columnas, date object y sales float
print(total_data.info()) # ves tipos de datos, valores nulos y memoria usada, todo de un vistazo. float64(1), object(1)

print(total_data.describe()) # ESTADISTICAS de cada columna,

#Descripción y analisis de las columnas: Sales: Media 525, STD 275, min 54, mediana 521, max 1000

# Paso 3: Preparación de datos
total_data['date'] = pd.to_datetime(total_data['date'])  # convertir a tipo fecha
total_data = total_data.sort_values('date')              # asegurar orden temporal
total_data = total_data.set_index('date')                # poner fecha como índice

# Comprobar si la frecuencia es diaria
print(pd.infer_freq(total_data.index))  #  'D' (diaria)

import matplotlib.pyplot as plt

plt.figure(figsize=(12,5))
plt.plot(total_data['sales'])
plt.title('Ventas diarias')
plt.xlabel('Fecha')
plt.ylabel('Ventas')
plt.show()

#Análisis de la serie temporal
#Aquí identificamos tendencia, estacionalidad y ruido con una descomposición STL (o seasonal_decompose).

from statsmodels.tsa.seasonal import STL

stl = STL(total_data['sales'], period=7)  # periodo semanal
res = stl.fit()

res.plot()
plt.show()


#Interpretación:
#Trend → tendencia creciente = crecimiento de ventas.
#Seasonal → patrón repetitivo (probablemente semanal).
#Resid → ruido (variaciones aleatorias).

#Prueba de estacionariedad (ADF)
#El modelo ARIMA necesita que la serie sea estacionaria. Lo verificamos con la prueba de Dickey-Fuller Aumentada.
#es decir, si sus propiedades estadísticas (media, varianza, covarianza) se mantienen constantes en el tiempo.

from statsmodels.tsa.stattools import adfuller

adf_result = adfuller(total_data['sales'])
print('ADF Statistic:', adf_result[0])
print('p-value:', adf_result[1])

if adf_result[1] < 0.05:
    print("✅ La serie es estacionaria.")
else:
    print("⚠️ La serie NO es estacionaria, aplicaremos diferenciación.")


#No es estacionaria, por lo que aplicamos diferencia:

sales_diff = total_data['sales'].diff().dropna()
plt.plot(sales_diff)
plt.title('Serie diferenciada (d=1)')
plt.show()

#Entrenamiento del modelo ARIMA
#Dividimos en train/test ( últimos 30 días como test) y entrenamos el modelo.

from statsmodels.tsa.arima.model import ARIMA

train = total_data[:-30]
test = total_data[-30:]

# Ajuste de modelo ARIMA(p,d,q)
model = ARIMA(train['sales'], order=(1,1,1))
result = model.fit()

print(result.summary())

#Indicadores de ajuste
#AIC = 1941.4 Y BIC = 1952.9 👉 Cuanto más bajos, mejor.

#Diagnóstico del modelo
#Ljung-Box (Q): 95.34, Prob(Q): 0.00
# Indica que aún hay autocorrelación en los residuos, por lo que el modelo no captura toda la estructura temporal.
#Jarque-Bera (JB): Prob(JB): 0.29  Los residuos parecen cercanos a la normalidad.
#Heteroskedasticity (H): 1.12, Prob(H): 0.55, No hay evidencia de heterocedasticidad (varianza constante).

#Conclusión práctica

#El modelo ARIMA(1,1,1) funciona, pero no es el óptimo. Hay indicios de autocorrelación en los residuos, 
# así que se podría probar una versión estacional o ajustar parámetros automáticos con auto_arima().

from pmdarima import auto_arima

auto_model = auto_arima(
    total_data['sales'],
    seasonal=True,
    m=12,                # suponiendo estacionalidad mensual
    stepwise=True,
    trace=True
)

print(auto_model.summary())


#Mejor modelo: ARIMA(1,1,1)(0,0,0)[12] intercept
#Esto significa que no se detectó estacionalidad significativa (por eso (0,0,0)[12]), 
# y que el modelo más eficiente es el ARIMA(1,1,1) con un intercepto (nivel medio).

#Calidad del modelo
#Métrica	Valor	Interpretación
#AIC = 1839.55	Excelente mejora vs el anterior (1941.4).	
#BIC = 1855.15	También menor que el anterior, lo cual confirma un mejor ajuste.	
#Ljung-Box Prob(Q) = 1.00	✅ No hay autocorrelación en los residuos (modelo bien ajustado).	
#Jarque-Bera Prob(JB) = 0.68	✅ Los residuos son normales.	
#Heteroskedasticity Prob(H) = 0.58	✅ Varianza constante.
#Ya no hay autocorrelación ni heterocedasticidad → ideal para hacer predicciones.

#----------------predicción

# predecir y graficar los próximos meses:

import matplotlib.pyplot as plt

# Predicción a futuro (por ejemplo, 12 periodos)
n_periods = 12
forecast, conf_int = auto_model.predict(n_periods=n_periods, return_conf_int=True)

# Crear índice de fechas futuras
forecast_index = pd.date_range(start=total_data.index[-1], periods=n_periods+1, freq='D')[1:]

# Graficar
plt.figure(figsize=(10, 5))
plt.plot(total_data.index, total_data['sales'], label='Datos reales')
plt.plot(forecast_index, forecast, label='Predicción', color='red')
plt.fill_between(forecast_index, conf_int[:,0], conf_int[:,1], color='pink', alpha=0.3)
plt.title('Predicción de ventas futuras')
plt.legend()
plt.show()

#Medir Rendimiento de serie temporal

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Dividir la serie (80% entrenamiento, 20% prueba)
train_size = int(len(total_data) * 0.8)
train, test = total_data['sales'][:train_size], total_data['sales'][train_size:]

# Entrenar el modelo en el conjunto de entrenamiento
from statsmodels.tsa.statespace.sarimax import SARIMAX

model = SARIMAX(train, order=(1,1,1))
results = model.fit()

# Predicciones sobre el conjunto de prueba
pred = results.get_forecast(steps=len(test))
pred_mean = pred.predicted_mean
conf_int = pred.conf_int()

# Evaluar el rendimiento
mae = mean_absolute_error(test, pred_mean)
rmse = np.sqrt(mean_squared_error(test, pred_mean))
mape = np.mean(np.abs((test - pred_mean) / test)) * 100

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")

#MAE (Error Absoluto Medio = 3.30): en promedio, las predicciones se desvían unos 3.3 puntos de los valores reales. 
# Muy bajo si se considera que los datos originales seguramente tienen valores bastante más altos 
# (por ejemplo, si el promedio ronda 100 o más).
#RMSE (Raíz del Error Cuadrático Medio = 4.08): penaliza más los errores grandes,
#  y sigue siendo bajo, lo que confirma que el modelo no tiene errores graves en ciertos puntos.
#MAPE (Error Porcentual Absoluto Medio = 0.36%): esto es bueno. 
# Significa que el  modelo predice con un error menor al 1 % promedio, prácticamente un ajuste casi perfecto.

# En resumen:
# El modelo SARIMAX está muy bien ajustado, capta la tendencia y estacionalidad de la serie temporal de forma casi ideal.

import joblib
joblib.dump(model, 'modelos/sarimax_model.pkl')

#Cargarlo fácilmente cuando se quiera usar:
#model = joblib.load('modelos/sarimax_model.pkl')

#Usarlo para predicciones futuras:
#future_forecast = model.predict(start=len(y), end=len(y)+11)
#print(future_forecast)