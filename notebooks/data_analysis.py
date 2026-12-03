# import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Make charts look professional
sns.set_theme(style="whitegrid")

# Display more columns
pd.set_option("display.max_columns", None)
# load cleaned dataset
df = pd.read_csv("data/train.csv")
df.head()
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
# check columns names and data types
print("Column Names and Data Types:")
print(df.dtypes)
# inspect dataset
df.describe(include="all")
# check for missing values
missing_values = df.isnull().sum()
# check duplicate rows
duplicate_rows = df.duplicated().sum()
