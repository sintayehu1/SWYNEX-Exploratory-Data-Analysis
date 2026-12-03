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
# check unique values for each column
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].unique()[:20])
# calculate summary statistics for numerical columns
numerical_summary = df.describe().T
numerical_summary
# calculate summary statistics for categorical columns
categorical_summary = df.describe(include="object").T
categorical_summary
