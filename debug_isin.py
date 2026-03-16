import os
import pandas as pd

DATA_DIR = "Data_2026"
isin = 'CA0585861085'

static = pd.read_excel(os.path.join(DATA_DIR, "Static_2025.xlsx"))
static = static[static['Region'] == 'AMER'].set_index('ISIN')
print(f"CA dans static  : {isin in static.index}")

co2 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_1_Y_2025.xlsx"), index_col=0)
print(f"CA dans co2_s1  : {isin in co2.index}")

rev = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col=0)
print(f"CA dans rev     : {isin in rev.index}")

prices = pd.read_excel(os.path.join(DATA_DIR, "DS_RI_T_USD_M_2025.xlsx"), index_col=0)
print(f"CA dans prices  : {isin in prices.index}")

common = static.index.intersection(co2.index).intersection(rev.index).intersection(prices.index)
print(f"CA dans common  : {isin in common}")

# Vérifier toutes les lignes vides dans Revenue
rev_full = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col=0)
rev_full = rev_full.apply(pd.to_numeric, errors='coerce')

empty_rev = rev_full[rev_full.isna().all(axis=1)]
print(f"\nFirmes sans aucune donnée Revenue : {len(empty_rev)}")
print(empty_rev.index.tolist())

# Ajoute dans debug_isin.py
results = pd.read_excel('Data_2026/SAAM_Part1_Results.xlsx', 
                        sheet_name='Revenue', index_col=0)
empty = results[results.isna().all(axis=1)]
print(f"\nLignes vides dans export Revenue : {len(empty)}")
print(empty.index.tolist())

# Charger l'univers final
static_final = pd.read_excel('Data_2026/SAAM_Part1_Results.xlsx', 
                              sheet_name='Static', index_col=0)
universe = static_final.index

# Les 7 firmes avec revenue vide dans l'export
problematic = pd.Index(['CA0585861085', 'CA09228F1036', 'CA11271J1075', 
                        'CA6979001089', 'CA74935Q1072', 'CA8676EP1086', 'US69047Q1022'])

overlap = problematic.intersection(universe)
print(f"Firmes sans revenue DANS l'univers final : {len(overlap)}")
print(overlap.tolist())

rev_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col=0)
for isin in ['CA0585861085', 'CA09228F1036', 'CA11271J1075', 
             'CA6979001089', 'CA74935Q1072', 'CA8676EP1086', 'US69047Q1022']:
    if isin in rev_raw.index:
        row = rev_raw.loc[isin]
        print(f"{isin} : {row.unique()[:5]}")
    else:
        print(f"{isin} : ABSENT du fichier brut")

static_final = pd.read_excel('Data_2026/SAAM_Part1_Results.xlsx', 
                              sheet_name='Static', index_col=0)
universe = static_final.index

problematic = pd.Index(['CA0585861085', 'CA09228F1036', 'CA11271J1075', 
                        'CA6979001089', 'CA74935Q1072', 'CA8676EP1086', 'US69047Q1022'])

overlap = problematic.intersection(universe)
print(f"Firmes sans revenue DANS l'univers final : {len(overlap)}")
print(overlap.tolist())

rev_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col=0)
prices_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_RI_T_USD_M_2025.xlsx"), index_col=0)
co2_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_1_Y_2025.xlsx"), index_col=0)

problematic = ['CA0585861085', 'CA09228F1036', 'CA11271J1075', 
               'CA6979001089', 'CA74935Q1072', 'CA8676EP1086', 'US69047Q1022']

for isin in problematic:
    in_rev    = isin in rev_raw.index
    in_prices = isin in prices_raw.index
    in_co2    = isin in co2_raw.index
    print(f"{isin} → rev={in_rev} | prices={in_prices} | co2={in_co2}")


mv_m_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_MV_T_USD_M_2025.xlsx"), index_col=0)
co2_s2_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_2_Y_2025.xlsx"), index_col=0)

problematic = ['CA0585861085', 'CA09228F1036', 'CA11271J1075', 
               'CA6979001089', 'CA74935Q1072', 'CA8676EP1086', 'US69047Q1022']

for isin in problematic:
    in_mv_m   = isin in mv_m_raw.index
    in_co2_s2 = isin in co2_s2_raw.index
    print(f"{isin} → mv_m={in_mv_m} | co2_s2={in_co2_s2}")
