from prophet import Prophet
import mlflow.pyfunc
from mlflow.models import infer_signature
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt


class ProphetWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input):
        # model_input must include a 'ds' column (timestamp)
        return self.model.predict(model_input)[["ds", "yhat"]]
    

df = pd.read_excel(
    "historico3años.xlsx",
    sheet_name=0
)

#remove the last row as it has a null value
df=df.iloc[:-1]

df=df[60818:61802]

#filter the dataframe
df = df[ (df['Interfaz(Consulta 2 con Prestaciones de Red)'] == 'hl4fela1-101__4/2/1')]

# Select only the desired columns
df = df[["Dia(Consulta 2 con Prestaciones de Red)",'Intervalo Hora(Consulta 2 con Prestaciones de Red)', "MBPS_IN"]]


df['hour'] = df['Intervalo Hora(Consulta 2 con Prestaciones de Red)'].str.replace('h', '', regex=False).astype(int)
df['ds'] = pd.to_datetime(df['Dia(Consulta 2 con Prestaciones de Red)']) + pd.to_timedelta(df['hour'], unit='h')

df.rename(columns={
    "MBPS_IN": "y"
}, inplace=True)

#drop unneeded columns
df = df[['ds', 'y']]

#make sure 
if df['ds'].isnull().any():
    raise ValueError("First column could not be fully converted to datetime.")



# Chronological split 
train_percent=0.4
split_index = int(len(df) * train_percent)
df_Train = df.iloc[:split_index]
df_test = df.iloc[split_index:]

X_test=df_test.iloc[:,0].to_frame()
y_test=df_test.iloc[:,1].to_frame()

model = Prophet(interval_width=0.95,daily_seasonality=True, weekly_seasonality=True,yearly_seasonality=False)

model.fit(df_Train)
y_pred = model.predict(X_test)

# Calculate metrics
mse = mean_squared_error(y_test, y_pred["yhat"])
mae = mean_absolute_error(y_test, y_pred["yhat"])
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred["yhat"])
mape = (np.abs(y_test.values.flatten() - y_pred["yhat"].values.flatten()) / y_test.values.flatten()).mean() * 100

# Set our tracking server uri for logging
#mlflow.set_tracking_uri(uri="http://127.0.0.1:8080")

# Create a new MLflow Experiment
mlflow.set_experiment("polystar forecasting")


# Log the model
with mlflow.start_run(run_name="combined columns ds"):
   

    dataset = mlflow.data.from_pandas(
        df,
        source="polystar code 1\MLFlow\historico3años.xlsx",
        name="historico3años sheet0 reduced filterred "
    )

    mlflow.log_input(dataset, context="full dataset")

    # Log the loss metric
    mlflow.log_metric("mse", mse)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)
    mlflow.log_metric("mape", mape)

    # Infer the model signature
    signature = infer_signature(df_Train, model.predict(df_Train))

    mlflow.pyfunc.log_model(
        name="prophet_model",
        signature=signature,
        python_model=ProphetWrapper(model),
        input_example=df_Train,
    )



plt.figure(figsize=(12,6))
plt.plot(df_test['ds'], y_test, label="Actual")
plt.plot(df_test['ds'], y_pred['yhat'], label="Predicted")
plt.fill_between(df_test['ds'], y_pred['yhat_lower'], y_pred['yhat_upper'], alpha=0.2)
plt.legend()
plt.show()