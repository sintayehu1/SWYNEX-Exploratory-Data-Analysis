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
# save summary statistics to CSV files
numerical_summary.to_csv("output/summary_statistics.csv")
categorical_summary.to_csv("output/categorical_summary.csv")
# calculate statistics for numerical columns
print("Average age:", round(df["Age"].mean(), 2))
print("Median age:", round(df["Age"].median(), 2))
print("Average fare:", round(df["Fare"].mean(), 2))
print("Minimum fare:", df["Fare"].min())
print("Maximum fare:", df["Fare"].max())
#calculate number of survivors and non-survivors
survivor_count = df["Survived"].value_counts()
print("\nSurvivor Count:")
print(survivor_count)
# calculate percentage of survivors
survivor_percentage = df["Survived"].mean() * 100
print("\nSurvivor Percentage:")
print(survivor_percentage)
# create chart for survivors
plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Survived", palette="Set2")

plt.title("Number of Survivors and Non-Survivors")
plt.xlabel("Survival Status")
plt.ylabel("Number of Passengers")
plt.xticks([0, 1], ["Did Not Survive", "Survived"])

plt.tight_layout()
plt.savefig("../outputs/figures/survival_count.png", dpi=300)
plt.show()