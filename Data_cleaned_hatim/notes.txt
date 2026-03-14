import pandas as pd
import os
import numpy as np

# Directory where your raw Excel files are stored
DATA_DIR = "Data_2026"

def load_static(region="AMER"):
    """
    # PART 1: LOAD STATIC DATA
    # This function reads the company descriptions (Name, ISIN, Region).
    # It filters the universe to only include the region assigned to your group.
    """
    path = os.path.join(DATA_DIR, "Static_2025.xlsx")
    df = pd.read_excel(path)
    
    # Remove hidden spaces in column names (e.g., 'Region ' -> 'Region')
    df.columns = df.columns.str.strip()
    
    initial_count = len(df)
    # Apply the regional filter (mandatory project step)
    df = df[df['Region'] == region]
    
    print(f"📊 [Filtre Région] : {initial_count} total -> {len(df)} dans '{region}'")
    return df.set_index('ISIN')

def load_CO2():
    """
    # PART 2: LOAD CARBON DATA
    # Loads Scope 1 and Scope 2 emissions.
    # Combines them to get 'Total Emissions' (E_i,Y) as required by the project.
    """
    s1 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_1_Y_2025.xlsx"), index_col='ISIN')
    s2 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_2_Y_2025.xlsx"), index_col='ISIN')
    
    # Keep only numeric columns (Yearly data) and drop company names/meta info
    s1 = s1.select_dtypes(include=[np.number])
    s2 = s2.select_dtypes(include=[np.number])
    
    # Sum Scope 1 and Scope 2. If one value is missing, fill_value=0 keeps the other.
    df_CO2 = s1.add(s2, fill_value=0)
    
    # Forward-fill missing values (Project Rule: Use the previous year's data)
    return df_CO2.ffill(axis=1)

def load_rev():
    """
    # PART 3: LOAD REVENUE DATA
    # Loads annual revenue and converts units.
    # Project requirement: Revenue in thousands USD must be converted to millions USD.
    """
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col='ISIN')
    df = df.select_dtypes(include=[np.number])
    
    # Unit conversion: (Thousands / 1000 = Millions) for Carbon Intensity calculation
    df = df / 1000
    
    # Forward-fill gaps using previous year's revenue
    return df.ffill(axis=1)

def load_prices():
    """
    # PART 4: LOAD PRICE INDEX (RI)
    # Cleans the column headers (Dates) and applies the Low-Price filter.
    """
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_RI_T_USD_M_2025.xlsx"), index_col='ISIN')
    
    # Remove columns containing company names so only dates remain
    cols_to_drop = [c for c in df.columns if 'NAME' in str(c).upper()]
    df = df.drop(columns=cols_to_drop)
    
    # Convert column names to actual Python Date objects for easy filtering later
    df = df.apply(pd.to_numeric, errors='coerce')
    df.columns = pd.to_datetime(df.columns, errors='coerce')
    df = df.loc[:, df.columns.notna()]
    
    # MANDATORY CLEANING: Treat prices below 0.5 as missing to avoid extreme returns
    df[df < 0.5] = np.nan
    
    # Carry the last valid price forward (stays in market even if data is missing briefly)
    return df.ffill(axis=1)

def filter_stale_prices(prices_df, threshold=0.5, start_year=2004, end_year=2013):
    """
    # PART 5: LIQUIDITY FILTER (STALE PRICES)
    # Calculates the % of zero-return months in the 10-year initialization window.
    # Excludes illiquid firms (threshold usually 50%).
    """
    # Focus only on the 2004-2013 window for estimation
    mask = (prices_df.columns.year >= start_year) & (prices_df.columns.year <= end_year)
    window = prices_df.loc[:, mask]
    
    if window.empty:
        return prices_df
        
    # Calculate returns (month-to-month change)
    returns = window.pct_change(axis=1, fill_method=None)
    
    # Find proportion of months where the price did not change (return = 0)
    prop_zero = (returns == 0).sum(axis=1) / returns.shape[1]
    
    # Keep only firms that trade frequently enough
    filtered_df = prices_df.loc[prop_zero <= threshold]
    print(f"📊 [Filtre Liquidité] : {len(prices_df)} entreprises -> {len(filtered_df)} (Stale prices < {threshold*100}%)")
    return filtered_df

def clean_all(region="AMER"):
    """
    # PART 6: MAIN WORKFLOW
    # Coordinates the loading and applies the "Intersection" rule.
    """
    print(f"--- Démarrage du nettoyage ---")
    
    # Step 1: Run all loading functions
    static = load_static(region)
    co2 = load_CO2()
    rev = load_rev()
    prices = load_prices()
    
    # Step 2: Ensure companies exist in ALL datasets (Static, Prices, CO2, Revenue)
    common_isins = static.index.intersection(prices.index)\
                               .intersection(co2.index)\
                               .intersection(rev.index)
    
    # Step 3: Carbon Data Requirement
    # Exclude firms that have no carbon data at all in the system
    has_carbon_df = co2.loc[common_isins].dropna(how='all')
    
    # Step 4: Final Liquidity Check
    prices_filtered = filter_stale_prices(prices.loc[has_carbon_df.index])
    final_isins = prices_filtered.index
    
    print(f"✅ Nettoyage terminé. Univers final : {len(final_isins)} entreprises.")
    
    # Renvoie les dataframes filtrés et prêts pour la Partie II
    return static.loc[final_isins], co2.loc[final_isins], rev.loc[final_isins], prices_filtered


# --- SAVING SECTION ---

# 1. Define the absolute path to your folder
# The 'r' ensures Windows backslashes don't cause errors
output_path = r'C:\Users\samid\SAAM-Project\akli'

# 2. Create the folder if it doesn't exist
if not os.path.exists(output_path):
    os.makedirs(output_path)

# 3. Execute the cleaning function to get the dataframes
static_cl, co2_cl, rev_cl, prices_cl = clean_all(region="AMER")

# 4. Save the files
# index=True is mandatory to keep the ISIN column for Part 2
static_cl.to_csv(os.path.join(output_path, "Static_clean.csv"), index=True)
co2_cl.to_csv(os.path.join(output_path, "CO2_clean.csv"), index=True)
rev_cl.to_csv(os.path.join(output_path, "Revenue_clean.csv"), index=True)
prices_cl.to_csv(os.path.join(output_path, "Prices_clean.csv"), index=True)

# 5. Calculate and save Returns (Percent change of prices)
# We drop the first column (.iloc[:, 1:]) because the first month has no return
returns_cl = prices_cl.pct_change(axis=1, fill_method=None).iloc[:, 1:]
returns_cl.to_csv(os.path.join(output_path, "Returns_clean.csv"), index=True)

print(f"✅ All cleaned files are now saved in: {output_path}")