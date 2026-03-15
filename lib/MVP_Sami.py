import pandas as pd
import numpy as np

# 1. LOAD THE CLEANED DATA

returns_df = pd.read_csvreturns_df = pd.read_csv("C:/Users/samid/SAAM-Project/Data_cleaned_hatim/Returns_clean.csv")
co2_df = pd.read_csv("C:/Users/samid/SAAM-Project/Data_cleaned_hatim/CO2_clean.csv")

# Set ISIN as index for easier alignment
returns_df.set_index(returns_df.columns[1], inplace=True)
co2_df.set_index(co2_df.columns[1], inplace=True)

# Drop the first column (likely 'Name' or an index from previous save)
returns_df = returns_df.iloc[:, 1:]
co2_df = co2_df.iloc[:, 1:]

# Convert column names to datetime to slice easily
returns_df.columns = pd.to_datetime(returns_df.columns)
co2_df.columns = pd.to_datetime(co2_df.columns)

# 2. DEFINE PARAMETERS
years = range(2013, 2025)
tau = 120  # 10 years * 12 months
min_obs = 36 # 3 years * 12 months 

# Dictionary to store results for each year
portfolio_data = {}

# 3. ROLLING WINDOW CALCULATION
for Y in years:
    # Define the end of the estimation period (Dec of year Y)
    end_date = pd.Timestamp(year=Y, month=12, day=31)
    
    # Slice the returns for the 10-year window
    # We find the index of the end_date and take the 120 months leading up to it
    idx_end = returns_df.columns.get_indexer([end_date], method='pad')[0]
    window_returns = returns_df.iloc[:, idx_end - tau + 1 : idx_end + 1]
    
    # --- CRITERION 1: Sufficient Return Observations ---
    # Count non-NaN values for each firm in the window
    obs_count = window_returns.count(axis=1)
    firms_with_returns = obs_count[obs_count >= min_obs].index
    
    # --- CRITERION 2: Carbon Data Availability ---
    # Check if carbon data exists for year Y
    # Note: co2_df columns are yearly. We look for the column matching year Y.
    carbon_col = [c for c in co2_df.columns if c.year == Y]
    if not carbon_col:
        continue
        
    carbon_data_Y = co2_df[carbon_col[0]]
    firms_with_carbon = carbon_data_Y[carbon_data_Y.notna()].index
    
    # --- FINAL INVESTMENT SET FOR YEAR Y ---
    # Intersection of both criteria
    investment_set = firms_with_returns.intersection(firms_with_carbon)
    
    # Filter return window for these firms and fill NaNs with 0 (for the matrix calc)
    # Note: Simple mean/cov on sparse data usually requires handling NaNs
    final_returns = window_returns.loc[investment_set].T.fillna(0)
    
    # --- CALCULATE MOMENTS ---
    mu_hat = final_returns.mean() # 
    sigma_matrix = final_returns.cov() # 
    
    # Store results
    portfolio_data[Y] = {
        "investment_set": investment_set.tolist(),
        "mu": mu_hat,
        "sigma": sigma_matrix,
        "n_firms": len(investment_set)
    }
    
    print(f"Year {Y}: Investment set includes {len(investment_set)} firms.")

print("\nMoments calculation complete.")

##Handling Missing Values: In the code above, I used .fillna(0) for the covariance calculation. In your report, you should justify if you chose to fill with 0, the mean, or if you used a pairwise covariance method.The "Carbon Driver": Note that by the rules in Section 3.1, you must also keep track of the carbon intensities ($CI$) of these specific firms for the next part of the project.Out-of-Sample Logic: This code ensures no "look-ahead bias" because at the end of 2013, we only use data from 2004-2013 to decide the weights for 2014#

