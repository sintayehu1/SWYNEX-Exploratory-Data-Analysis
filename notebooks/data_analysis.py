# import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
# Make charts look professional
sns.set_theme(style="whitegrid")

# Display more columns
pd.set_option("display.max_columns", None)
# load cleaned dataset
df = pd.read_csv("../data/train.csv")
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
numerical_summary = df.select_dtypes(include=[np.number]).describe().T
numerical_summary
# calculate summary statistics for categorical columns
categorical_columns = df.select_dtypes(
    include=["object", "string"]
).columns

categorical_summary = df[categorical_columns].describe().T
categorical_summary
# save summary statistics to CSV files
output_dir = Path("../outputs")
output_dir.mkdir(parents=True, exist_ok=True)

numerical_summary.to_csv(output_dir / "summary_statistics.csv")
categorical_summary.to_csv(output_dir / "categorical_summary.csv")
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
plt.savefig(output_dir / "figures" / "survival_count.png", dpi=300)
plt.show()
# calculate survival rate by sex
gender_survival = df.groupby("Sex")["Survived"].agg(
    Passengers="count",
    Survivors="sum",
    Survival_Rate="mean"
)

gender_survival["Survival_Rate"] = (
    gender_survival["Survival_Rate"] * 100
).round(2)

gender_survival
# create chart for survival rate by sex
plt.figure(figsize=(7, 5))

sns.barplot(
    data=df,
    x="Sex",
    y="Survived",
    estimator="mean",
    errorbar=None,
    palette="pastel"
)

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig(output_dir / "figures" / "survival_by_gender.png", dpi=300)
plt.show()
# calculate survival by passenger class
class_survival = df.groupby("Pclass")["Survived"].agg(
    Passengers="count",
    Survivors="sum",
    Survival_Rate="mean"
)

class_survival["Survival_Rate"] = (
    class_survival["Survival_Rate"] * 100
).round(2)

class_survival
# create chart for survival rate by passenger class
plt.figure(figsize=(7, 5))

sns.barplot(
    data=df,
    x="Pclass",
    y="Survived",
    estimator="mean",
    errorbar=None,
    palette="viridis"
)

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig(output_dir / "figures" / "survival_by_class.png", dpi=300)
plt.show()
# analyze survival by age group
plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="Age", bins=30, kde=True, color="steelblue")

plt.title("Distribution of Passenger Ages")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig(output_dir / "figures" / "age_distribution.png", dpi=300)
plt.show()
# calculate age survival statistics
print("Youngest passenger:", df["Age"].min())
print("Oldest passenger:", df["Age"].max())
print("Average age:", round(df["Age"].mean(), 2))
print("Median age:", round(df["Age"].median(), 2))
# analyze survival age and survival together
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teenager", "Young Adult", "Adult", "Senior"]
)
# Calculate survival by age group
age_group_survival = df.groupby(
    "AgeGroup",
    observed=False
)["Survived"].agg(
    Passengers="count",
    Survivors="sum",
    Survival_Rate="mean"
)

age_group_survival["Survival_Rate"] = (
    age_group_survival["Survival_Rate"] * 100
).round(2)

age_group_survival
# create chart for survival rate by age group
plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="AgeGroup",
    y="Survived",
    estimator="mean",
    errorbar=None,
    palette="coolwarm"
)

plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(output_dir / "figures" / "survival_by_age_group.png", dpi=300)
plt.show()
# analyze family size
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
family_survival = df.groupby("FamilySize")["Survived"].agg(
    Passengers="count",
    Survivors="sum",
    Survival_Rate="mean"
)

family_survival["Survival_Rate"] = (
    family_survival["Survival_Rate"] * 100
).round(2)

family_survival
# create chart for survival rate by family size
plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="FamilySize",
    y="Survived",
    estimator="mean",
    errorbar=None,
    color="teal"
)

plt.title("Survival Rate by Family Size")
plt.xlabel("Family Size")
plt.ylabel("Survival Rate")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig(output_dir / "figures" / "survival_by_family_size.png", dpi=300)
plt.show()
# analyze fare distribution
plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="Fare", color="orange")

plt.title("Fare Distribution and Outliers")
plt.xlabel("Fare")

plt.tight_layout()
plt.savefig(output_dir / "figures" / "fare_boxplot.png", dpi=300)
plt.show()
# indentify high fare outliers
q1 = df["Fare"].quantile(0.25)
q3 = df["Fare"].quantile(0.75)
iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

fare_outliers = df[
    (df["Fare"] < lower_bound) |
    (df["Fare"] > upper_bound)
]

print("Number of fare outliers:", len(fare_outliers))
fare_outliers.head()
# create correlation matrix
correlation_columns = [
    "Survived",
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize"
]

correlation_matrix = df[correlation_columns].corr()
correlation_matrix
# create heatmap for correlation matrix
correlation_columns = [
    "Survived",
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize"
]

correlation_matrix = df[correlation_columns].corr()

correlation_matrix