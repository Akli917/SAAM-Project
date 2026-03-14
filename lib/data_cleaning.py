# ============================================================
# PART 1 — DATA CLEANING
# ============================================================

import pandas as pd
import os
import numpy as np

# Updated destination folder as requested
output_folder = '../SAAM-Project/Data_cleaned_hatim'
os.makedirs(output_folder, exist_ok=True)

# ------------------------------------------------------------
# 1. LOAD DATA (FIXED SKIPROWS & PATHS)
# ------------------------------------------------------------
# We use skiprows=[1] to skip the error row ($$ER...) but keep Dates as headers.
prices_m = pd.read_excel("../Data_2026/DS_RI_T_USD_M_2025.xlsx", skiprows=[1])
prices_y = pd.read_excel("../Data_2026/DS_RI_T_USD_Y_2025.xlsx", skiprows=[1])
mv_m = pd.read_excel("../Data_2026/DS_MV_T_USD_M_2025.xlsx", skiprows=[1])
mv_y = pd.read_excel("../Data_2026/DS_MV_T_USD_Y_2025.xlsx", skiprows=[1])
scope1 = pd.read_excel("../Data_2026/DS_CO2_SCOPE_1_Y_2025.xlsx", skiprows=[1])
scope2 = pd.read_excel("../Data_2026/DS_CO2_SCOPE_2_Y_2025.xlsx", skiprows=[1])
revenue = pd.read_excel("../Data_2026/DS_REV_Y_2025.xlsx", skiprows=[1])
static = pd.read_excel("../Data_2026/Static_2025.xlsx")
rf_df = pd.read_excel("../Data_2026/Risk_Free_Rate_2025.xlsx")

# ------------------------------------------------------------
# 2. CONVERT DATASTREAM ERRORS TO NaN
# ------------------------------------------------------------
datastream_errors = [
    "$$ER: E100,INVALID CODE OR EXPRESSION ENTERED",
    "$$ER: 0904,NO DATA AVAILABLE"
]

prices_m.iloc[:,2:] = prices_m.iloc[:,2:].replace(datastream_errors, pd.NA)
scope1.iloc[:,2:] = scope1.iloc[:,2:].replace(datastream_errors, pd.NA)
scope2.iloc[:,2:] = scope2.iloc[:,2:].replace(datastream_errors, pd.NA)
revenue.iloc[:,2:] = revenue.iloc[:,2:].replace(datastream_errors, pd.NA)

# ------------------------------------------------------------
# 3. CONVERT ALL DATA TO NUMERIC
# ------------------------------------------------------------
def convert_numeric(df):
    numeric_part = df.iloc[:,2:].apply(pd.to_numeric, errors="coerce")
    return pd.concat([df.iloc[:,:2], numeric_part], axis=1)

prices_m = convert_numeric(prices_m)
prices_y = convert_numeric(prices_y)
mv_m = convert_numeric(mv_m)
mv_y = convert_numeric(mv_y)
scope1 = convert_numeric(scope1)
scope2 = convert_numeric(scope2)
revenue = convert_numeric(revenue)

# ------------------------------------------------------------
# 4. SELECT & FILTER NORTH AMERICA FIRMS
# ------------------------------------------------------------
north_america = static[static["Region"] == "AMER"]
isin_na = north_america["ISIN"]

def filter_and_reset(df, isins):
    return df[df.iloc[:,1].isin(isins)].reset_index(drop=True)

prices_m = filter_and_reset(prices_m, isin_na)
scope1 = filter_and_reset(scope1, isin_na)
scope2 = filter_and_reset(scope2, isin_na)
revenue = filter_and_reset(revenue, isin_na)
mv_m = filter_and_reset(mv_m, isin_na)

# ------------------------------------------------------------
# 5. REMOVE FIRMS WITH ZERO PRICE DATA
# ------------------------------------------------------------
valid_mask = prices_m.iloc[:,2:].notna().any(axis=1)

prices_m = prices_m[valid_mask].reset_index(drop=True)
scope1 = scope1[valid_mask].reset_index(drop=True)
scope2 = scope2[valid_mask].reset_index(drop=True)
revenue = revenue[valid_mask].reset_index(drop=True)
mv_m = mv_m[valid_mask].reset_index(drop=True)

# ------------------------------------------------------------
# 6. LOW PRICE RULE (< 0.5) & FFILL
# ------------------------------------------------------------
prices_only = prices_m.iloc[:, 2:]
prices_only[prices_only < 0.5] = np.nan
prices_m.iloc[:, 2:] = prices_only

prices_m.iloc[:,2:] = prices_m.iloc[:,2:].ffill(axis=1)
scope1.iloc[:,2:] = scope1.iloc[:,2:].ffill(axis=1)
scope2.iloc[:,2:] = scope2.iloc[:,2:].ffill(axis=1)
revenue.iloc[:,2:] = revenue.iloc[:,2:].ffill(axis=1)

# ------------------------------------------------------------
# 7. STALE PRICES FILTER (10-YEAR WINDOW: 2004-2013)
# ------------------------------------------------------------
temp_prices = prices_m.copy()
date_cols = pd.to_datetime(temp_prices.columns[2:], errors='coerce')

# Mask for the liquidity testing period
mask_2004_2013 = (date_cols >= "2004-01-01") & (date_cols <= "2013-12-31")
window_data = temp_prices.iloc[:, 2:].iloc[:, mask_2004_2013]

# Calculate returns in window to count zeros
window_returns = window_data.pct_change(axis=1, fill_method=None)
prop_zero = (window_returns == 0).sum(axis=1) / window_returns.shape[1]

valid_firms = prop_zero <= 0.5

# Apply final liquidity filter
prices_m = prices_m[valid_firms].reset_index(drop=True)
scope1 = scope1[valid_firms].reset_index(drop=True)
scope2 = scope2[valid_firms].reset_index(drop=True)
revenue = revenue[valid_firms].reset_index(drop=True)
mv_m = mv_m[valid_firms].reset_index(drop=True)

print(f"📊 [Liquidity Filter]: Kept {valid_firms.sum()} firms.")

# ------------------------------------------------------------
# 8. FINAL CALCULATIONS (RETURNS & CO2)
# ------------------------------------------------------------
ids = prices_m.iloc[:, :2]
# Adding fill_method=None tells Python exactly how to handle the empty spaces
returns_only = prices_m.iloc[:, 2:].pct_change(axis=1, fill_method=None).iloc[:, 1:]
returns = pd.concat([ids, returns_only], axis=1)

co2_vals = scope1.iloc[:,2:] + scope2.iloc[:,2:]
co2_total = pd.concat([scope1.iloc[:,:2], co2_vals], axis=1)

# ------------------------------------------------------------
# 9. SAVE TO C:\Users\samid\SAAM-Project\Data_cleaned_hatim
# ------------------------------------------------------------
prices_m.to_csv(os.path.join(output_folder, "Prices_clean.csv"), index=False)
returns.to_csv(os.path.join(output_folder, "Returns_clean.csv"), index=False)
co2_total.to_csv(os.path.join(output_folder, "CO2_clean.csv"), index=False)
revenue.to_csv(os.path.join(output_folder, "Revenue_clean.csv"), index=False)
mv_m.to_csv(os.path.join(output_folder, "MV_monthly_clean.csv"), index=False)

# Annualize Risk Free
rf_df["RF_annual"] = (1 + rf_df.iloc[:,1])**12 - 1
rf_df.to_excel(os.path.join(output_folder, "Risk_Free_Rate_annualized.xlsx"), index=False)

print(f"✅ Success! Files are in {output_folder}")