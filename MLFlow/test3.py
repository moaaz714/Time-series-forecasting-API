import pandas as pd
import matplotlib.pyplot as plt
from Clickhouse4Prophet import Clickhouse4prophet as clk
# Replace with your input and output paths
input_file = "polystar code 1/MLFlow/example_air_passengers.csv"
output_file = "historico.csv"

# Read Excel file
df = pd.read_csv(input_file)

click = clk()

click.send_dataframe_to_clickhouse(df = df, table = "example_air_passengers")
