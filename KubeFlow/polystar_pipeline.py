from typing import Dict, List
from kfp import dsl
from kfp import compiler
import kfp

from kfp.dsl import Input, Output, Dataset, Model, component
from kfp.v2.dsl import Metrics

# Step 1: Load Dataset
@dsl.component(base_image="python:3.9")
def load_data(
    input_path: str,   # should be like s3://datasets/historico3años.xlsx
    output_csv: Output[Dataset]
):
    import subprocess
    subprocess.run(["pip", "install", "pandas", "openpyxl", "s3fs"], check=True)

    import pandas as pd

    # Storage options for MinIO (default creds)
    storage_opts = {
        "key": "minio",
        "secret": "minio123",
        "client_kwargs": {"endpoint_url": "http://minio-service.kubeflow:9000"}
    }

    if input_path.endswith(".xlsx"):
        df = pd.read_excel( input_path, engine="openpyxl", storage_options=storage_opts )
    else:
        df = pd.read_csv( input_path, storage_options=storage_opts )

    df.to_csv(output_csv.path, index=False)



# Step 2: Preprocess Generic Time Series Data
@dsl.component(base_image="python:3.9")
def preprocess_data(
    test_size: float,
    input_csv: Input[Dataset], 
    output_train: Output[Dataset], 
    output_test: Output[Dataset]
):
    import subprocess
    subprocess.run(["pip", "install", "pandas", "scikit-learn"], check=True)

    import pandas as pd
    from sklearn.model_selection import train_test_split

    # Load dataset (Excel instead of CSV)
    df = pd.read_csv(input_csv.path, engine="openpyxl")

    # Ensure at least two columns
    assert df.shape[1] >= 2, "Dataset must have at least two columns (date + value)."

    # Convert first column to datetime
    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], errors="coerce")

    # Validate datetime
    if df.iloc[:, 0].isnull().any():
        raise ValueError("First column could not be fully converted to datetime.")

    df = df.rename(columns={df.columns[0]: "ds"})
    df = df.rename(columns={df.columns[1]: "y"})


    # Keep only first two columns
    df = df.iloc[:, :2]

    # Sort by date to ensure time order
    df = df.sort_values("ds").reset_index(drop=True)

    # Debug info
    print("Dataset shape after selecting first two columns:", df.shape)
    print("\n")
    print("Data head: \n")
    print(df.head())
    # Split train-test (80-20), **no shuffle**
    train_df, test_df = train_test_split(df, test_size=test_size, shuffle=False)

    # Save processed train and test sets (still save as CSV outputs)
    train_df.to_csv(output_train.path, index=False)
    test_df.to_csv(output_test.path, index=False)

    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    
# Step 3: Train Prophet Model
@dsl.component(base_image="python:3.9")
def train_model(train_data: Input[Dataset], model_output: Output[Model]):

    import subprocess
    subprocess.run(["pip", "install", "pandas", "prophet", "joblib"], check=True)

    import pandas as pd
    from prophet import Prophet
    from joblib import dump

    # Load training data
    train_df = pd.read_csv(train_data.path)
    print("Shape of train_df:", train_df.shape)
    print(train_df.head())



    # Train model
    model = Prophet()
    model.fit(train_df)

    # Save model
    dump(model, model_output.path)


# Step 4: Evaluate Model
@dsl.component(base_image="python:3.9")
def evaluate_model(test_data: Input[Dataset],  model: Input[Model], metrics_output: Output[Dataset]):
    import subprocess
    subprocess.run(["pip", "install", "pandas", "scikit-learn", "matplotlib", "joblib","numpy"], check=True)

    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import matplotlib.pyplot as plt
    from joblib import load
    import numpy as np

    # Load test data
    test_df = pd.read_csv(test_data.path)

    # Split into features/target if needed
    X_test = test_df.iloc[:, 0]  # e.g. "date" or "ds"
    y_test = test_df.iloc[:, 1]  # e.g. "value" or "y"  
    X_test=X_test.to_frame()
    y_test=y_test.to_frame()


    # Load model
    model = load(model.path)

    # Predict
    y_pred = model.predict(X_test)

    #metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Log metrics to Kubeflow
    Metrics.log_metric("mae", float(mae))
    Metrics.log_metric("mse", float(mse))
    Metrics.log_metric("rmse", float(rmse))
    Metrics.log_metric("r2", float(r2))

    

# Define the pipeline
@dsl.pipeline(name="prophet-pipeline" , description="pipeline made with prophet in mind")
def ml_pipeline(data_path: str="", test_size_percentage: float = 0.2):
    # Step 1: Load Dataset
    load_op = load_data(input_path=data_path)

    # Step 2: Preprocess Data
    preprocess_op = preprocess_data(test_size=test_size_percentage , input_csv=load_op.outputs["output_csv"])

    # Step 3: Train Model
    train_op = train_model(train_data=preprocess_op.outputs["output_train"])

    # Step 4: Evaluate Model
    evaluate_op = evaluate_model(test_data=preprocess_op.outputs["output_test"], model=train_op.outputs["model_output"]) 

# Compile the pipeline
if __name__ == "__main__":
    compiler.Compiler().compile(pipeline_func=ml_pipeline, package_path="prophet_pipeline_v0.yaml")
    print("done compiling")