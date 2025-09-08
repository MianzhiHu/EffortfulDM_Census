import pandas as pd
import numpy as np
import geopandas as gpd
from prince import FAMD

# ======================================================================================================================
# Read Data
# ======================================================================================================================
# Read the CSV file into a DataFrame
data = pd.read_csv('./Data/acs1_data_cleaned.csv')
variable_summary = pd.read_csv('./Data/acs1_filtered_variables.csv')
print(data.shape)

# Convert all columns to their appropriate data types
numeric_cols = variable_summary[variable_summary['Categorical'] == 'N']['Variable'].tolist()
categorical_cols = variable_summary[variable_summary['Categorical'] == 'Y']['Variable'].tolist()
for col in data.columns:
    if col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='raise')
    elif col in categorical_cols:
        data[col] = data[col].astype('category')
    else:
        print(f'Warning: Column {col} not found in variable summary.')

dtype = data.dtypes
print(dtype)

# ======================================================================================================================
# Factor Analysis of Mixed Data (FAMD)
# ======================================================================================================================
famd = FAMD(
    n_components=20,
    n_iter=10,
    copy=True,
    check_input=True,
    engine="sklearn",
    random_state=42
).fit(data)

# after you created numeric_cols / categorical_cols and casted types:
card = (data[categorical_cols]
        .apply(lambda s: s.astype('category').cat.categories.size)
        .sort_values(ascending=False))

print("Top 20 categorical columns by #levels:")
print(card.head(20))

# also check numeric columns that look categorical (small distinct count)
num_card = data[numeric_cols].nunique().sort_values(ascending=False)
print("\nNumeric columns with suspiciously many unique values (top 20):")
print(num_card.head(20))