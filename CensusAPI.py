from census import Census
import requests
from us import states
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from functools import reduce
import geopandas as gpd

# ======================================================================================================================
# Data Extraction
# ======================================================================================================================
# Prepare for the API call
api_key = "652ba082c38062b1b88301e1f2070a36aa21ff92"
year = 2023
id_columns = ['SERIALNO', 'SPORDER']

# Define the API url for the ACS 1-year PUMS variables
acs1_var_link = f'https://api.census.gov/data/{year}/acs/acs1/pums/variables.json'

# Make the API call
acs1_var = requests.get(acs1_var_link).json()

# Extract all variable names as a list
var_df = pd.DataFrame(acs1_var['variables']).T.reset_index().sort_values(by='index').reset_index(drop=True)

# Remove flags and replicate variables
var_df = var_df[~var_df['label'].str.contains('allocation flag', case=False)]
var_df = var_df[~var_df['label'].str.contains('replicate', case=False)]

# Remove predicate variables
predicate_vars = ['for', 'in', 'ucgid']
var_df = var_df[~var_df['index'].isin(predicate_vars)]

variables_of_interest = var_df['index'].tolist()
print(len(variables_of_interest))

# The server does not allow too many variables in one request, so we limit to 50 variables per batch (48 + 2 id columns)
batch1 = variables_of_interest[0:48]
batch2 = variables_of_interest[48:96]
batch3 = variables_of_interest[96:144]
batch4 = variables_of_interest[144:192]
batch5 = variables_of_interest[192:]
print(len(batch5)) # Should be 31 variables in the last batch


# Define the API url for the ACS 1-year PUMS data
def get_acs1_url(variables, year, api_key):
    # detect if the id columns are included, if not, add them
    variables = id_columns + [v for v in variables if v not in id_columns]
    var_string = ','.join(variables)
    var_string = "&".join(var_string.rsplit(",", 1)) # substitute the last "," with "&"
    acs1 = f'https://api.census.gov/data/{year}/acs/acs1/pums?get={var_string}&key={api_key}'
    return acs1


# Define the API urls for each batch
acs1_urls = [get_acs1_url(batch, year, api_key) for batch in [batch1, batch2, batch3, batch4, batch5]]

# Get the data for each batch and merge them into a single DataFrame
acs1_data_batch1 = requests.get(acs1_urls[0]).json()
print(f'Batch 1 retrieved with {len(acs1_data_batch1)-1} records and {len(acs1_data_batch1[0])} variables.')
acs1_data_batch2 = requests.get(acs1_urls[1]).json()
print(f'Batch 2 retrieved with {len(acs1_data_batch2)-1} records and {len(acs1_data_batch2[0])} variables.')
acs1_data_batch3 = requests.get(acs1_urls[2]).json()
print(f'Batch 3 retrieved with {len(acs1_data_batch3)-1} records and {len(acs1_data_batch3[0])} variables.')
acs1_data_batch4 = requests.get(acs1_urls[3]).json()
print(f'Batch 4 retrieved with {len(acs1_data_batch4)-1} records and {len(acs1_data_batch4[0])} variables.')
acs1_data_batch5 = requests.get(acs1_urls[4]).json()
print(f'Batch 5 retrieved with {len(acs1_data_batch5)-1} records and {len(acs1_data_batch5[0])} variables.')

# Merge the data batches based on id columns
dfs = [pd.DataFrame(batch[1:], columns=batch[0]) for batch in
       [acs1_data_batch1, acs1_data_batch2, acs1_data_batch3, acs1_data_batch4, acs1_data_batch5]]
acs1_data = reduce(lambda left, right: pd.merge(left, right, on=id_columns), dfs)
print(acs1_data.shape)

acs1_data_original = acs1_data.copy()

# ======================================================================================================================
# Data Preprocessing
# ======================================================================================================================
# acs1_data = pd.read_csv('./Data/acs1_data.csv')
variable_summary = pd.read_csv('./Data/acs1_filtered_variables.csv')

na_coding = variable_summary[variable_summary['Categorical'] == 'N']
print(na_coding.shape) # 41 numeric variables with NA coding

# Detect how many NaN values are there in each numeric variable
na_dict = {}
for var in na_coding['Variable']:
    na_values = na_coding[na_coding['Variable'] == var]['N/A'].values.tolist()[0].split(',')
    na_values = [int(x.strip()) for x in na_values]
    count = acs1_data[acs1_data[var].isin(na_values)].shape[0]
    perc = count / acs1_data.shape[0] * 100
    na_dict[var] = {'na_values': na_values, 'count': count, 'percentage': perc}
    # Turn these values into NaN in the DataFrame
    acs1_data[var] = acs1_data[var].replace(na_values, pd.NA)
    print(f'Variable: {var}; NA values: {na_values}; Count: {count}; Percentage: {perc:.2f}%')

# Save the na_dict to a DataFrame
na_df = pd.DataFrame.from_dict(na_dict, orient='index').reset_index().rename(columns={'index': 'Variable'})
na_df['na_values'] = na_df['na_values'].apply(lambda x: ', '.join(map(str, x)))
na_df.to_csv('./Data/acs1_na_values.csv', index=False)

# To maximally preserve the data, we remove columns with more than 20% missing values
cols_to_remove = na_df[na_df['percentage'] > 25]['Variable'].tolist()
print(f'Removing {len(cols_to_remove)} columns with more than 20% missing values.')
acs1_data = acs1_data.drop(columns=cols_to_remove)
print(acs1_data.shape)

# Now remove rows with any missing values in the remaining columns
acs1_data = acs1_data.dropna()
print(acs1_data.shape)

# Adjust income variables
# Because the adjustment factor for housing dollar amounts (ADJHSG) was 1.00 for 2023,
# we only need to record the adjustment factor for income dollar amounts (ADJINC)
adjustment_vars = var_df[var_df['label'].str.contains('ADJINC', case=False)]['index'].tolist()
adjinc = pd.to_numeric(acs1_data['ADJINC'].unique())

for var in adjustment_vars:
    if var in acs1_data.columns:
        print(f'Adjusting variable: {var}')
        acs1_data[var] = acs1_data[var].astype(float) * adjinc

# Remove the adjustment factor variable
acs1_data = acs1_data.drop(columns=['ADJHSG', 'ADJINC'])

# Remove the weight variables
weight_vars = ['WGTP', 'PWGTP']
acs1_data = acs1_data.drop(columns=weight_vars)

# Remove all identification columns
cols_to_remove = [
    'RT', # Record Type
    'SERIALNO', # Housing unit serial number
    'SPORDER', # Person number
    'CONCAT_ID', # Concatenated person ID
    'RECORD_TYPE', # Record type (duplicate of RT)
    'RESMODE' # Response mode
]
acs1_data = acs1_data.drop(columns=cols_to_remove)
print(acs1_data.shape)

# # We saved the filtered variable names with ID columns and weight columns removed (variables with >10% missing values were not removed)
# filtered_var = acs1_data.columns.tolist()
# filtered_var = pd.DataFrame(filtered_var, columns=['Variable'])
# filtered_var.to_csv('./Data/acs1_filtered_variables.csv', index=False)
# print(filtered_var)

# Save all the data
for i, batch in enumerate(dfs):
    batch.to_csv(f'./Data/acs1_data_batch{i+1}.csv', index=False)
acs1_data_original.to_csv('./Data/acs1_data.csv', index=False)
acs1_data.to_csv('./Data/acs1_data_cleaned.csv', index=False)

# ======================================================================================================================
# Create a crosswalk between PUMA and ZIP codes
# ======================================================================================================================
# Load the PUMA shapefile
puma = gpd.read_file("Data/ipums_puma_2020/ipums_puma_2020.shp")

# Load ZCTA shapefile
zcta = gpd.read_file("Data/tl_2020_us_zcta520/tl_2020_us_zcta520.shp")
zcta = zcta.to_crs(puma.crs)

# Spatial join: find ZIPs that intersect with each PUMA
joined = gpd.sjoin(puma, zcta, how="inner", predicate="intersects")
joined = joined[['State', 'STATEFIP', 'PUMA', 'Name', 'ZCTA5CE20']].drop_duplicates().reset_index(drop=True)

# Save the crosswalk
joined.to_csv('./Data/PUMA_ZCTA_crosswalk.csv', index=False)


# # ======================================================================================================================
# # Data Cleaning
# # ======================================================================================================================
# # convert the data types into numeric
# df = df.apply(pd.to_numeric, errors='coerce')
# print(df.dtypes)
#
# # rename the columns
# df['SEX'] = df['SEX'].replace({1: 'Male', 2: 'Female'})
# df['SEX'] = pd.Categorical(df['SEX'], categories=['Male', 'Female'], ordered=True)
#
# # remove missing values by replacing -19999 income with NaN
# df['PINCP'] = df['PINCP'].replace(-19999, pd.NA)
# print(df['PINCP'].isna().sum())
# df = df.dropna(subset=['PINCP'])
#
# print(f'Maximum income: {df["PINCP"].max()}; Minimum income: {df["PINCP"].min()}')
# print(f'Maximum age: {df["AGEP"].max()}; Minimum age: {df["AGEP"].min()}')
#
# # ======================================================================================================================
# # Plot the data
# # ======================================================================================================================
# # plot the income as a function of age
# plt.figure(figsize=(10, 6))
# sns.lineplot(data=df, x='AGEP', y='PINCP', hue='SEX', estimator='mean', errorbar=('ci', 99))
# plt.title('Income as a function of Age')
# plt.xticks(range(df["AGEP"].min(), df["AGEP"].max(), 5))
# plt.xlim(df["AGEP"].min(), df["AGEP"].max())
# plt.xlabel('Age')
# plt.ylabel('Income')
# plt.savefig('income.png', dpi=600)
# plt.show()
#

