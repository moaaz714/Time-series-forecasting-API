from prophet import Prophet
import mlflow.pyfunc
from mlflow.models import infer_signature
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
from Clickhouse4Prophet import Clickhouse4prophet
from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel
from scipy.stats import boxcox
from scipy.special import inv_boxcox
from statsmodels.tsa.arima.model import ARIMA
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

"""
train, evaluate and log the performance of a prophet instance using mlflow for machine learning ops. 

the model is then used to predict future values.

customisable use of prophet depending on the desired usecase.

it is strongly advised to provide a dataset with even time spacing

-----------------------------------------------------------------------------------------------------

prerequisites to use:

1- table exists on clickhouse in default dataset with provided name

2- first column is datetime and second column is the corresponding time series data the model will be trained on 

4- first column is a valid datetime data type value

5- second column is a valid int or float data type value

6- start_time and end_time must be valid datetime format YYYY-MM-DD HH:MM:SS.ms

7- prediction_frequency can only be "H" (hourly) , "D" (daily) , "M" (month end) or "MS" (month start)

8- SARIMA specifically needs strictly evenly placed timestamps

9- A given dataset can only be used to produce a single prediction df. To reuse the same Dataset, drop the old prediction table on clickhouse. 


"""

#TODO include mlflow run_id in dataset name in clickhouse to be able to reuse the same dataset for multiple predictions 
#TODO fix wrappers to actually be usable in deployment rather than placeholders

class ProphetWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input):
        # model_input must include a 'ds' column (timestamp)
        return self.model.predict(model_input)[["ds", "yhat"]]
    

class SarimaWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, p=1, d=1, q=1, 
                 P=0, D=0, Q=0, s=0):
        self.order = (p, d, q)
        self.seasonal_order = (P, D, Q, s)
        self.model_fit = None

    def fit(self, y_train: pd.Series):
        """Fit the ARIMA/SARIMA model on training data."""

        y_train['Boxcox'], lam = boxcox(y_train.iloc[:, 1])
        y_train["Boxcox_diff"] = y_train["Boxcox"].diff()
        y_train.dropna(inplace=True)

        model = ARIMA(y_train['Boxcox'], order=self.order,
              seasonal_order=self.seasonal_order).fit()
        self.model_fit = model.fit(disp=False)
        return self

    def predict(self, steps:int):

        """
        Forecasts the next len(model_input) steps.
        Expects model_input to be a DataFrame with a single column 'horizon'
        giving the forecast horizon length.
        """
        if self.model_fit is None:
            raise RuntimeError("Model must be fitted before calling predict().")
            
        forecast = self.model_fit.forecast(steps=steps)
        return forecast.values   






class TrainAndPredict:
    
    def __init__(self):
        self.clickhouse=Clickhouse4prophet()

    def visualise_forecast(self, table_name: str, df_train: pd.DataFrame, df_test: pd.DataFrame, forecasts,
                           prophet_enable: bool = False):
        """
        Creates an interactive plot comparing training, actual test, and forecasted data.
        If prophet_enable is True, it plots the uncertainty interval and highlights the forecast period.
        """
        # Get the column names from the dataframes
        col_x = df_train.columns[0]
        col_y = df_train.columns[1]

        # --- 1. Create a figure object ---
        fig = go.Figure()

        # --- 2. Add traces for historical data (always plotted) ---

        # Add the Training Data trace
        fig.add_trace(go.Scatter(
            x=df_train[col_x],
            y=df_train[col_y],
            mode='lines+markers',
            name='Training Data',
            line=dict(color='royalblue')
        ))

        # Add the Actual Test Data trace
        fig.add_trace(go.Scatter(
            x=df_test[col_x],
            y=df_test[col_y],
            mode='lines+markers',
            name='Actual Test Data',
            line=dict(color='mediumseagreen')
        ))

        # --- 3. Add traces for the forecast based on the model type ---

        if prophet_enable:
            # --- Prophet-specific plotting ---
            # 'forecasts' is expected to be a Prophet forecast DataFrame

            # Add the uncertainty interval (yhat_lower, yhat_upper) as a shaded area
            # Plot the upper bound first, transparently
            fig.add_trace(go.Scatter(
                x=forecasts['ds'],
                y=forecasts['yhat_upper'],
                mode='lines',
                line=dict(width=0), # Makes the line invisible
                showlegend=False,
                name='Upper Bound'
            ))
            # Plot the lower bound and fill the area 'tonexty' (to the upper bound)
            fig.add_trace(go.Scatter(
                x=forecasts['ds'],
                y=forecasts['yhat_lower'],
                mode='lines',
                line=dict(width=0), # Makes the line invisible
                fillcolor='rgba(255, 99, 71, 0.2)', # Semi-transparent fill
                fill='tonexty',
                showlegend=False,
                name='Lower Bound'
            ))

            # Add the main Prophet forecast line (yhat)
            fig.add_trace(go.Scatter(
                x=forecasts['ds'],
                y=forecasts['yhat'],
                mode='lines',
                name='Prophet Forecast (yhat)',
                line=dict(color='tomato')
            ))
        else:
            # --- Default/ARIMA plotting ---
            # 'forecasts' is expected to be a pandas Series
            fig.add_trace(go.Scatter(
                x=df_test[col_x],
                y=forecasts,
                mode='lines',
                name='ARIMA Forecast',
                line=dict(color='tomato', dash='dot') # Dashed line for distinction
            ))

        # --- 4. Update the layout for a polished look ---
        fig.update_layout(
            title=f"Model Forecast for: {table_name}",
            xaxis_title="Date / Time Step",
            yaxis_title="Value",
            template='plotly_dark',
            legend=dict(x=0.01, y=0.98) # Position the legend
        )

        # Add a background color for the forecast period ONLY if Prophet is enabled
        if prophet_enable:
            fig.add_vrect(
                x0=df_test[col_x].iloc[0],
                x1=df_test[col_x].iloc[-1],
                fillcolor="rgba(70, 70, 70, 0.2)",
                layer="below",
                line_width=0,
            )

        # --- 5. Show and save the plot ---

        if(prophet_enable):
            fig.write_html(f"prophet_{table_name}_forecast_comparison.html")
        else:
            fig.write_html(f"sarima_{table_name}_forecast_comparison.html")

        fig.show()  


    def prophet_predict(
            self,
            table_name:str,
            start_time:str,
            end_time:str,
            daily_seasonality: bool = False,
            weekly_seasonality:bool = False, 
            yearly_seasonality:bool = True,
            seasonality_mode: Optional[str] = None,
            interval_width: float=0.95,
            train_percent: float = 0.8,
            experiment_name: str ="polystar forecasting",
            run_name: Optional[str] = None,
            model_name: str ="Prophet",
            prediction_frequency:str ="D"

    ) :
        """
        seasonality_mode can only be additive or multiplicative
        
        """
    
        try:
            start_time = pd.to_datetime(start_time)
        except Exception as e:
            raise(ValueError(f"❌ Failed to parse start_time: {start_time} ({e})"))
              

        try:
            end_time = pd.to_datetime(end_time)
        except Exception as e:
            raise(ValueError(f"❌ Failed to parse end_time: {end_time} ({e})"))

        
        
            
        #read the csv
        df=self.clickhouse.get_dataframe(table=table_name)
        
        #checking df pre-requisites
        
        first_col = df.iloc[:, 0]

        try:
            df.iloc[:, 0] = pd.to_datetime(first_col, errors='raise') 
        except Exception as e:
            raise TypeError(f"The first column could not be converted to datetime: {e}")
            

        if df.iloc[:, 0].isnull().any():
            raise ValueError("First column could not be fully converted to datetime.")

        # Rename columns in-place and drop the rest
        df = df.rename(columns={df.columns[0]: "ds", df.columns[1]: "y"})
        df = df.iloc[:, :2] 
        
        df.dropna(inplace=True)

        #train
        split_index = int(len(df) * train_percent)
        df_Train = df.iloc[:split_index]
        df_test = df.iloc[split_index:]


        X_test=df_test.iloc[:,0].to_frame()
        y_test=df_test.iloc[:,1].to_frame()

        model = Prophet(interval_width=interval_width,daily_seasonality=daily_seasonality,
                         weekly_seasonality=weekly_seasonality,yearly_seasonality=yearly_seasonality, seasonality_mode = seasonality_mode)


        model.fit(df_Train)

        # evaluate
        y_pred = model.predict(X_test)

        self.visualise_forecast(table_name = table_name , df_test = df_test , df_train = df_Train , forecasts = y_pred
                                , prophet_enable = True )

       
        mse = mean_squared_error(y_test, y_pred["yhat"])
        mae = mean_absolute_error(y_test, y_pred["yhat"])
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred["yhat"])
        mape = (np.abs(y_test.values.flatten() - y_pred["yhat"].values.flatten()) / y_test.values.flatten()).mean() * 100


        #Log

        mlflow.set_experiment(experiment_name)

        hyperparams = {

        "daily_seasonality": daily_seasonality,
        "weekly_seasonality": weekly_seasonality,
        "yearly_seasonality": yearly_seasonality,
        "interval_width": interval_width,
        "train_percent": train_percent,
        "seasonality_mode": seasonality_mode

        }

        with mlflow.start_run(run_name=run_name):
        

            dataset = mlflow.data.from_pandas(
                df,
                name=table_name
            )
        
            mlflow.log_input(dataset, context="full dataset")

            mlflow.log_params(hyperparams)

            # Log the loss metric
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)
            mlflow.log_metric("mape", mape)

            # Infer the model signature
            signature = infer_signature(df_Train, model.predict(df_Train))

            mlflow.pyfunc.log_model(
                name = model_name,
                signature = signature,
                python_model = ProphetWrapper(model),
                input_example = df_Train,
            )   
        

        #evaluation and logging done 
        #-----------------------------------------------------------------------
        #-----------------------------------------------------------------------
        #-----------------------------------------------------------------------

        #Retrain a model instance using the full dataframe

        fully_trained_model = Prophet(interval_width=interval_width,daily_seasonality=daily_seasonality,
                         weekly_seasonality=weekly_seasonality,yearly_seasonality=yearly_seasonality, seasonality_mode = seasonality_mode)
        
        fully_trained_model.fit(df)

        #use the fully trained model to produce a prediction and store it

        future_range = pd.date_range( start = start_time, end = end_time, freq = prediction_frequency )
        future_range=  pd.DataFrame({"ds": future_range})

        prediction = fully_trained_model.predict( future_range )

        prediction_name = "prediction_prophet_" + table_name
        self.clickhouse.send_dataframe_to_clickhouse(df = prediction , table = prediction_name )
    

    def sarima_predict(
            self,
            table_name:str,
            steps: int = 100,
            p: int = 1,
            d: int = 1,
            q: int = 1,
            PS: int = 1,
            DS: int = 1,
            QS: int = 1,
            s: int = 7,
            boxcox_enable: bool = False,
            train_percent: float = 0.8,
            experiment_name: str ="polystar forecasting",
            run_name: Optional[str] = None,
            model_name: str ="Sarima",
           

    ) :
        
        """
        
        SARIMA produces forecasts that have the same time spacing as the training data

        All y values need to be positive for boxcox to work. however, sarima performs better when y's mean is around 0
        which is provided by boxcox. boxcox is disabled by default but can be enabled in the request body 


        p → autoregressive (AR) order → number of lagged observations included.

        d → differencing order → how many times the data is differenced to make it stationary.

        q → moving average (MA) order → size of the moving average window (lagged forecast errors).
        
        P → seasonal autoregressive order.

        D → seasonal differencing order.

        Q → seasonal moving average order.

        s → length of the seasonality (e.g., 12 for monthly data with yearly seasonality).

        """     
        
        print("printing works")

        #read the csv
        df=self.clickhouse.get_dataframe(table=table_name)
        
        #checking df pre-requisites
        
        first_col = df.iloc[:, 0]

        try:
            df.iloc[:, 0] = pd.to_datetime(first_col, errors='raise') 
        except Exception as e:
            raise TypeError(f"The first column could not be converted to datetime: {e}")
            

        if df.iloc[:, 0].isnull().any():
            raise ValueError("First column could not be fully converted to datetime.")

        # Rename columns in-place and drop the rest
        
        data = df.iloc[:, :2]  

        data.dropna(inplace=True)


        if(boxcox_enable):
            #Apply boxcox to obtain stationarry data

            print("boxcox enabled")

            data['Boxcox'], lam = boxcox(data.iloc[:, 1])
            data["Boxcox_diff"] = data["Boxcox"].diff()
            data.dropna(inplace=True)
            

        #train
        split_index = int(len(data) * train_percent)
        df_Train = data.iloc[:split_index]
        df_test = data.iloc[split_index:]

        X_test=df_test.iloc[:,0].to_frame()
        y_test=df_test.iloc[:,1]

        print("done splitting")


        if(boxcox_enable):

            model = ARIMA(df_Train['Boxcox'], order=(p, d, q),
                seasonal_order=(PS, DS, QS, s)).fit()
            boxcox_forecasts = model.forecast(steps=len(X_test))
            forecasts = inv_boxcox(boxcox_forecasts, lam)
           

        else:
            model = ARIMA(df_Train.iloc[:,1], order=(p, d, q),
                seasonal_order=(PS, DS, QS, s)).fit()
            forecasts = model.forecast(steps=len(X_test))
            
        print("done forecasting")

        self.visualise_forecast(table_name = table_name , df_test = df_test , df_train = df_Train , forecasts = forecasts )

        # evaluate
        y_true = np.array(y_test)
        y_pred = np.array(forecasts)

        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        mape = (np.abs(y_true.flatten() - y_pred.flatten()) / y_true.flatten()).mean() * 100


        #Log

        mlflow.set_experiment(experiment_name)

        hyperparams = {

        "p": p,
        "d": d,
        "q": q,
        "PS": PS,
        "DS": DS,
        "QS": QS,
        "s": s,
        "boxcox_enable": boxcox_enable,
        "train_percent": train_percent

        }

        with mlflow.start_run(run_name=run_name):
        

            dataset = mlflow.data.from_pandas(
                data,
                name=table_name
            )
        
            mlflow.log_input(dataset, context="full dataset")

            mlflow.log_params(hyperparams)

            # Log the loss metric
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)
            mlflow.log_metric("mape", mape)


            # Infer the model signature
            if(boxcox_enable):
                signature = infer_signature(df_Train['Boxcox'], forecasts)
                mlflow.pyfunc.log_model(
                name = model_name,
                signature = signature,
                python_model = SarimaWrapper(model),
                input_example = df_Train["Boxcox"].to_frame(),
                )
            else:
                signature = infer_signature(df_Train.iloc[:,1], forecasts)
                mlflow.pyfunc.log_model(
                name = model_name,
                signature = signature, 
                python_model = SarimaWrapper(model),
                input_example = df_Train.iloc[:,1].to_frame(),
                )   


       
            
           
        

        #evaluation and logging done 
        #-----------------------------------------------------------------------
        #-----------------------------------------------------------------------
        #-----------------------------------------------------------------------

        #Retrain a model instance using the full dataframe and use it to produce a prediction

        if(boxcox_enable):
            fully_trained_model = ARIMA(data['Boxcox'], order=(p, d, q),
                seasonal_order=(PS, DS, QS, s)).fit()
            boxcox_forecasts = fully_trained_model.forecast(steps=steps)
            final_forecasts = inv_boxcox(boxcox_forecasts, lam)
        else:
            fully_trained_model = ARIMA(data.iloc[:,1], order=(p, d, q),
                seasonal_order=(PS, DS, QS, s)).fit()
            final_forecasts = fully_trained_model.forecast(steps=steps)
      
        print("done forecasting final")  


        freq = pd.infer_freq(data.iloc[:,0])
        step = pd.tseries.frequencies.to_offset(freq)

        last_date = data.iloc[-1,0]

        forecast_index = pd.date_range( start=last_date + step, periods = steps, freq=step )

        forecast_df = pd.DataFrame({"ds": forecast_index , "y": final_forecasts})

        print("everything done, will send data to clickhouse")

        prediction_name = "prediction_sarima_" + table_name
        self.clickhouse.send_dataframe_to_clickhouse(df = forecast_df , table = prediction_name )


#TODO create mstl_predict

#packaging as an api


app=FastAPI()


class ProphetPredictionRequest(BaseModel):
    table_name:str
    start_time:str
    end_time:str
    daily_seasonality: bool = False
    weekly_seasonality: bool = False
    yearly_seasonality: bool = True
    interval_width: float=0.95
    train_percent: float = 0.8
    experiment_name: str ="polystar forecasting"
    prediction_frequency:str = "D"
    seasonality_mode:str = 'additive' 
    run_name: Optional[str] = None
    model_name: Optional[str] =None
    
 
class SarimaPredictionRequest(BaseModel):

    table_name:str
    steps:int = 100
    p:int = 1
    d:int = 1
    q:int = 1
    PS:int = 1
    DS:int = 1
    QS:int = 1
    s:int = 7
    boxcox_enable:bool = False
    train_percent: float = 0.8
    experiment_name: str ="polystar forecasting"
    run_name: Optional[str] = None
    model_name: str ="Sarima"

class MSTLPredictionRequest(BaseModel):

    #TODO create MSTL prediction req

    table_name:str



if __name__ == "__main__":
    
    print("placeholder")


@app.post("/predict/prophet")
def predict(req: ProphetPredictionRequest):
    model_instance=TrainAndPredict()
    return model_instance.prophet_predict(
        
        table_name           = req.table_name,
        start_time           = req.start_time,
        end_time             = req.end_time,
        daily_seasonality    = req.daily_seasonality,
        weekly_seasonality   = req.weekly_seasonality,
        yearly_seasonality   = req.yearly_seasonality,
        interval_width       = req.interval_width,
        train_percent        = req.train_percent,
        experiment_name      = req.experiment_name,
        run_name             = req.run_name,
        model_name           = req.model_name,
        prediction_frequency = req.prediction_frequency,   
        seasonality_mode     = req.seasonality_mode   
        
        )

@app.post("/predict/sarima")
def predict(req: SarimaPredictionRequest):
    model_instance=TrainAndPredict()
    return model_instance.sarima_predict(
        
        table_name           = req.table_name,
        p                    =req.p,
        d                    =req.d,
        q                    =req.q,
        PS                    =req.PS,
        DS                    =req.DS,
        QS                    =req.QS,
        s                    =req.s,
        boxcox_enable        =req.boxcox_enable,
        steps                =req.steps,
        train_percent        = req.train_percent,
        experiment_name      = req.experiment_name,
        run_name             = req.run_name,
        model_name           = req.model_name,
                
        )

"""@app.post("/predict/mstl")
def predict(req: MSTLPredictionRequest):
    model_instance=TrainAndPredict()
    return model_instance.mstl_predict(
        
        #TODO : add the mstl request body     
        
        )"""




#TODO pick a graphing library and make the function that graphs a table and saves the result in some folder.

#TODO create graphing API out of the function in the above point

