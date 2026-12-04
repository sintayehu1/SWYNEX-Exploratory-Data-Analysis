# SWYNEX Exploratory Data Analysis

## Project Overview

This project performs exploratory data analysis on the cleaned dataset from Task 1.

The purpose of the analysis is to calculate summary statistics, identify patterns and trends, detect potential outliers, and present useful findings using charts.

## Dataset

The dataset used in this project is the cleaned dataset prepared during Task 1.

Original dataset source:

[Insert your original public dataset link]

## Tools Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

## Analysis Performed

The analysis includes:

- Dataset structure inspection
- Summary statistics
- Missing-value verification
- Duplicate-value verification
- Survival-rate analysis
- Gender comparison
- Passenger-class comparison
- Age distribution analysis
- Family-size analysis
- Fare outlier analysis
- Correlation analysis

## Key Insights

1. The overall survival rate was approximately 38.38%.
2. Female passengers had a higher survival rate than male passengers. This suggests that gender was strongly associated with survival outcomes.
3. Passengers in first class had a higher survival rate than passengers in second and third class.
4. Most passengers were young or middle-aged adults. Very young children and elderly passengers represented smaller groups.
5. The fare distribution contained high-value outliers. These passengers may have purchased premium tickets or traveled as part of expensive group bookings.
6. 
Survival rates varied according to family size. Passengers traveling with small families may have had different outcomes from solo travelers or passengers in very large families.

## Project Files

- `data/train.csv` - Cleaned dataset
- `notebooks/data_analysis.py` - Complete analysis notebook
- `outputs/figures/` - Charts produced during analysis
- `outputs/summary_statistics.csv` - Numerical summary statistics
- `outputs/categorical_analysis_summary.csv` - Main analysis results

## Conclusion

The exploratory analysis revealed meaningful relationships between survival, gender, passenger class, age, family size, and fare. The visualizations and summary statistics provide a clear overview of the dataset and prepare it for further statistical analysis or machine learning.