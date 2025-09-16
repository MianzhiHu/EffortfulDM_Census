import pandas as pd
import numpy as np
import geopandas as gpd
from prince import FAMD

# # ======================================================================================================================
# # Read Data
# # ======================================================================================================================
# # Read the CSV file into a DataFrame
# data = pd.read_csv('./Data/acs1_data_cleaned.csv')
# variable_summary = pd.read_csv('./Data/acs1_filtered_variables.csv')
#
# # We first remove two overlapping crosswalk columns
# data = data.drop(columns=[
#     'SOCP',  # Standard Occupational Classification (SOC) system; overlaps with OCCP
#     'NAICSP'  # North American Industry Classification System (NAICS); overlaps with INDP
# ])
# print(data.shape)
#
# # Define numeric and categorical columns based on the variable summary
# numeric_cols = variable_summary[variable_summary['Categorical'] == 'N']['Variable'].tolist()
# categorical_cols = variable_summary[variable_summary['Categorical'] == 'Y']['Variable'].tolist()
#
# # Check if these columns exist in the data
# numeric_cols = numeric_cols if all(col in data.columns for col in numeric_cols) else [col for col in numeric_cols if col in data.columns]
# categorical_cols = categorical_cols if all(col in data.columns for col in categorical_cols) else [col for col in categorical_cols if col in data.columns]
#
# # get a list of categorical columns with high cardinality
# card = (data[categorical_cols].apply(lambda s: s.astype('category').cat.categories.size).sort_values(ascending=False))
# high_card_cols = card[card > 200].index.tolist()
# moderate_card_cols = card[(card > 100) & (card <= 200)].index.tolist()
# print(f"Categorical columns with more than 200 levels: {high_card_cols}; count: {len(high_card_cols)}")
# print(f"Categorical columns with 100-200 levels: {moderate_card_cols}; count: {len(moderate_card_cols)}")
#
# # Drop all the categorical columns with only one level observed in the data
# for col in categorical_cols:
#     if data[col].nunique() <= 1:
#         print(f"Dropping column {col} with {data[col].nunique()} unique values.")
#         data = data.drop(columns=[col])
#
#
# def reduce_cardinality(df, categorical_cols, threshold=20):
#     df_reduced = df.copy()
#     for col in categorical_cols:
#         if df_reduced[col].nunique() > threshold:
#             top_categories = df_reduced[col].value_counts().nlargest(threshold).index
#             df_reduced[col] = df_reduced[col].where(df_reduced[col].isin(top_categories), other='Other')
#             df_reduced[col] = df_reduced[col].astype('category')
#
#             # check the proportion of 'Other' category
#             other_proportion = (df_reduced[col] == 'Other').mean()
#             print(f"Column '{col}' reduced to {df_reduced[col].nunique()} categories. 'Other' proportion: {other_proportion:.2%}")
#     return df_reduced
#
# data = reduce_cardinality(data, high_card_cols, threshold=50)
# data = reduce_cardinality(data, moderate_card_cols, threshold=20)
#
# # Convert all columns to their appropriate data types
# for col in data.columns:
#     if col in numeric_cols:
#         data[col] = pd.to_numeric(data[col], errors='raise')
#     elif col in categorical_cols:
#         data[col] = data[col].astype('category')
#     else:
#         print(f'Warning: Column {col} not found in variable summary.')
#
# dtype = data.dtypes
# print(dtype)
#
# # Check if any column contains inf or NaN values
# if np.isinf(data.select_dtypes(include=[np.number])).values.any():
#     print("Data contains infinite values.")
# if data.isnull().values.any():
#     print("Data contains NaN values.")
#
# data.to_csv('./Data/acs1_data_reduced_cardinality.csv', index=False)

# ======================================================================================================================
# Factor Analysis of Mixed Data (FAMD)
# ======================================================================================================================
data = pd.read_csv('./Data/acs1_data_reduced_cardinality.csv')
print(data.shape)

famd = FAMD(
    n_components=20,
    n_iter=10,
    copy=True,
    check_input=True,
    engine="sklearn",
    random_state=42
).fit(data)