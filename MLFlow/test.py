import pandas as pd
from Clickhouse4Prophet import Clickhouse4prophet
import matplotlib.pyplot as plt


click=Clickhouse4prophet()


df=click.get_dataframe(table="yosemite_table_clean")
first_sixth_one_liner = df.iloc[:int(len(df) / 6)]


first_sixth_one_liner.plot(
    x='ds',
    y='y',
    figsize=(14, 7), # (width, height) in inches
    title='Time Series Plot of y over time',
    xlabel='Date',
    ylabel='Value (y)',
    grid=True,
    legend=False # The legend is often not needed for a single line
)
plt.show()
