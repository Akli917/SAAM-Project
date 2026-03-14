#============================================================
# PART 1 — DATA CLEANING
# ============================================================



import pandas as pd

import os



output_folder = "Data_cleaned_hatim"
os.makedirs(output_folder, exist_ok=True)



# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------



prices_m = pd.read_excel("Data_2026/DS_RI_T_USD_M_2025.xlsx", skiprows=[1])
prices_y = pd.read_excel("Data_2026/DS_RI_T_USD_Y_2025.xlsx", skiprows=[1])
mv_m = pd.read_excel("Data_2026/DS_MV_T_USD_M_2025.xlsx", skiprows=[1])
mv_y = pd.read_excel("Data_2026/DS_MV_T_USD_Y_2025.xlsx", skiprows=[1])
scope1 = pd.read_excel("Data_2026/DS_CO2_SCOPE_1_Y_2025.xlsx", skiprows=[1])
scope2 = pd.read_excel("Data_2026/DS_CO2_SCOPE_2_Y_2025.xlsx", skiprows=[1])
revenue = pd.read_excel("Data_2026/DS_REV_Y_2025.xlsx", skiprows=[1])
static = pd.read_excel("Data_2026/Static_2025.xlsx")

# ------------------------------------------------------------

# 2. CONVERT DATASTREAM ERRORS TO NaN

# ------------------------------------------------------------

datastream_errors = [
    "$SER: E100,INVALID CODE OR EXPRESSION ENTERED",
    "$SER: 0904,NO DATA AVAILABLE",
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
# 4. SELECT FIRMS FROM NORTH AMERICA
# ------------------------------------------------------------

north_america = static[static["Region"] == "AMER"]
print("Firms in North America:", north_america.shape)


# ------------------------------------------------------------
# 5. KEEP ONLY NORTH AMERICA FIRMS
# ------------------------------------------------------------



isin_na = north_america["ISIN"]
prices_m = prices_m[prices_m.iloc[:,1].isin(isin_na)]
prices_y = prices_y[prices_y.iloc[:,1].isin(isin_na)]
mv_m = mv_m[mv_m.iloc[:,1].isin(isin_na)]
mv_y = mv_y[mv_y.iloc[:,1].isin(isin_na)]
scope1 = scope1[scope1.iloc[:,1].isin(isin_na)]
scope2 = scope2[scope2.iloc[:,1].isin(isin_na)]
revenue = revenue[revenue.iloc[:,1].isin(isin_na)]
print("Prices monthly:", prices_m.shape)
print("Scope1:", scope1.shape)
print("Scope2:", scope2.shape)
print("Revenue:", revenue.shape)





# ------------------------------------------------------------
# 6. REMOVE FIRMS WITH NO PRICE DATA
# ------------------------------------------------------------



prices = prices_m.iloc[:,2:]
valid_prices = prices.notna().any(axis=1)
prices_m = prices_m[valid_prices]
scope1 = scope1[valid_prices]
scope2 = scope2[valid_prices]
revenue = revenue[valid_prices]



print("After removing firms with no prices:")

print("Prices:", prices_m.shape)

print("Scope1:", scope1.shape)

print("Scope2:", scope2.shape)

print("Revenue:", revenue.shape)





# ------------------------------------------------------------

# 7. LOW PRICE RULE

# ------------------------------------------------------------



prices = prices_m.iloc[:,2:]
prices[prices < 0.5] = pd.NA
prices_m.iloc[:,2:] = prices
print("Low price cleaning applied")





# ------------------------------------------------------------

# 8. HANDLE MISSING VALUES

# ------------------------------------------------------------



prices_m.iloc[:,2:] = prices_m.iloc[:,2:].ffill(axis=1)
scope1.iloc[:,2:] = scope1.iloc[:,2:].ffill(axis=1)
scope2.iloc[:,2:] = scope2.iloc[:,2:].ffill(axis=1)
revenue.iloc[:,2:] = revenue.iloc[:,2:].ffill(axis=1)



print("Missing values handled")

# ------------------------------------------------------------
# 9. COMPUTE MONTHLY RETURNS
# ------------------------------------------------------------
prices = prices_m.iloc[:,2:]
returns = prices.pct_change(axis=1,fill_method=None)
returns = returns.iloc[:,1:]
returns = pd.concat([prices_m.iloc[:,:2], returns], axis=1)
print("Returns shape:", returns.shape)

# ------------------------------------------------------------

# 10. STALE PRICES FILTER

# ------------------------------------------------------------



returns_data = returns.iloc[:,2:]
prop_zero = (returns_data == 0).sum(axis=1) / returns_data.shape[1]
threshold = 0.5
valid_firms = prop_zero <= threshold
returns = returns[valid_firms]
prices_m = prices_m[valid_firms]
scope1 = scope1[valid_firms]
scope2 = scope2[valid_firms]
revenue = revenue[valid_firms]
mv_m = mv_m[valid_firms]
mv_y = mv_y[valid_firms]

mv_m = mv_m[mv_m.iloc[:,1].isin(isin_na)][valid_firms]


print(f"📊 [Stale price filter]: {len(prop_zero)} firms -> {valid_firms.sum()} firms (threshold = {threshold*100}%)")





# ------------------------------------------------------------

# 11. COMPUTE TOTAL CO2 EMISSIONS

# ------------------------------------------------------------
co2_total = scope1.iloc[:,2:] + scope2.iloc[:,2:]
co2_total = pd.concat([scope1.iloc[:,:2], co2_total], axis=1)
print("CO2 total shape:", co2_total.shape)


# ------------------------------------------------------------
# 12. SAVE CLEAN DATA
# ------------------------------------------------------------


prices_m.to_csv(f"{output_folder}/Prices_clean.csv", index=False)
returns.to_csv(f"{output_folder}/Returns_clean.csv", index=False)
co2_total.to_csv(f"{output_folder}/CO2_clean.csv", index=False)
revenue.to_csv(f"{output_folder}/Revenue_clean.csv", index=False)
mv_m.to_csv(f"{output_folder}/MV_monthly_clean.csv", index=False)
mv_y.to_csv(f"{output_folder}/MV_yearly_clean.csv", index=False)


print(f"Clean datasets saved in {output_folder}")


# ------------------------------------------------------------
# 13. Annualize risk-free rates
# ------------------------------------------------------------
# Load the excel file

df = pd.read_excel("Data_2026/Risk_Free_Rate_2025.xlsx")
# Add the new column with annualized rates
df["RF_annual"] = (1 + df.iloc[:,1])**12 - 1  # capitalisation mensuelle
# save the file

df.to_excel("Risk_Free_Rate_2025_annualized.xlsx", index=False)
print("Risk-free rates annualized and saved with a new column.")

