import pandas as pd
import numpy as np
import os

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR   = "Data_2026"
OUTPUT_DIR = "Data_cleaned"
REGION     = "AMER"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. STATIC
# ============================================================

static = pd.read_excel(os.path.join(DATA_DIR, "Static_2025.xlsx"))
static.columns = static.columns.str.strip()
static = static[static['Region'] == REGION].copy()
static = static.set_index('ISIN')
isin_amer = static.index
print(f"✅ Static : {len(static)} firmes dans '{REGION}'")

# ============================================================
# 2. CO2 (SCOPE 1 + SCOPE 2)
# ============================================================

s1 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_1_Y_2025.xlsx"), index_col='ISIN')
s2 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_2_Y_2025.xlsx"), index_col='ISIN')

s1 = s1.select_dtypes(include=[np.number])
s2 = s2.select_dtypes(include=[np.number])

common_cols = s1.columns.intersection(s2.columns)
s1 = s1[common_cols]
s2 = s2[common_cols]

# Si un seul scope est NaN → on garde l'autre
# Si les DEUX sont NaN → total reste NaN
co2_raw = s1.add(s2, fill_value=0)
both_nan = s1.isna() & s2.isna()
co2_raw[both_nan] = np.nan

# Forward-fill : valeur manquante = valeur de l'année précédente
co2_raw = co2_raw.ffill(axis=1)
print(f"✅ CO2 chargé : {co2_raw.shape}")

# ============================================================
# 3. REVENUE (unités originales : milliers USD)
# ⚠️ La conversion en millions se fait au moment du calcul
#    de l'intensité carbone (Partie II), pas ici
# ============================================================

rev_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col='ISIN')
rev_raw = rev_raw.select_dtypes(include=[np.number])
rev_raw = rev_raw.ffill(axis=1)
print(f"✅ Revenue chargé : {rev_raw.shape}")

# ============================================================
# 4. MARKET CAP MENSUEL & ANNUEL
# ============================================================

mv_m_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_MV_T_USD_M_2025.xlsx"), index_col='ISIN')
mv_m_raw = mv_m_raw.drop(columns=[c for c in mv_m_raw.columns if 'NAME' in str(c).upper()], errors='ignore')
mv_m_raw = mv_m_raw.apply(pd.to_numeric, errors='coerce')
mv_m_raw.columns = pd.to_datetime(mv_m_raw.columns, errors='coerce')
mv_m_raw = mv_m_raw.loc[:, mv_m_raw.columns.notna()]
print(f"✅ MV mensuel chargé : {mv_m_raw.shape}")

mv_y_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_MV_T_USD_Y_2025.xlsx"), index_col='ISIN')
mv_y_raw = mv_y_raw.select_dtypes(include=[np.number])
print(f"✅ MV annuel chargé : {mv_y_raw.shape}")

# ============================================================
# 5. PRIX MENSUELS — CHARGEMENT
# ============================================================

prices_raw = pd.read_excel(os.path.join(DATA_DIR, "DS_RI_T_USD_M_2025.xlsx"), index_col='ISIN')
prices_raw = prices_raw.drop(columns=[c for c in prices_raw.columns if 'NAME' in str(c).upper()], errors='ignore')
prices_raw = prices_raw.apply(pd.to_numeric, errors='coerce')
prices_raw.columns = pd.to_datetime(prices_raw.columns, errors='coerce')
prices_raw = prices_raw.loc[:, prices_raw.columns.notna()]
print(f"✅ Prix mensuels chargés : {prices_raw.shape}")
print(f"   Période : {prices_raw.columns[0].date()} → {prices_raw.columns[-1].date()}")

# ============================================================
# 6. NETTOYAGE DES PRIX
# ============================================================

prices_clean = prices_raw.copy()

# ── 6a. Délisting ────────────────────────────────────────────
# Quand une firme est délistée, son prix passe à 0 à la 1ère
# date NaN après son dernier prix valide → return = -100%
def apply_delisting(row):
    last = row.last_valid_index()
    if last is None:
        return row
    after = row[row.index > last]
    if len(after) > 0:
        row = row.copy()
        row.iloc[row.index.get_loc(after.index[0])] = 0.0
    return row

prices_clean = prices_clean.apply(apply_delisting, axis=1)
print("✅ Délisting traité")

# ── 6b. Prix < 0.5 → NaN ────────────────────────────────────
low_mask = (prices_clean > 0) & (prices_clean < 0.5)
print(f"✅ Prix < 0.5 remplacés par NaN : {low_mask.sum().sum()} cellules")
prices_clean[low_mask] = np.nan

# ⚠️ PAS de ffill sur les prix — évite les prix stales artificiels

# ============================================================
# 7. CALCUL DES RETURNS MENSUELS
# ============================================================

# R_t = P_t / P_{t-1} - 1
# - Pas de fill_method : les NaN restent NaN (voulus)
# - clip(-1) : return minimal = -100% (prix ne peut pas être négatif)
returns_clean = prices_clean.pct_change(axis=1, fill_method=None).iloc[:, 1:]
returns_clean = returns_clean.clip(lower=-1.0)
print(f"✅ Returns calculés : {returns_clean.shape}")
print(f"   Période : {returns_clean.columns[0].date()} → {returns_clean.columns[-1].date()}")

# ============================================================
# 8. UNIVERS FINAL — INTERSECTION DE TOUS LES DATASETS
# ============================================================

# Garder uniquement les firmes présentes dans TOUS les datasets
common = (isin_amer
          .intersection(prices_clean.index)
          .intersection(co2_raw.index)
          .intersection(rev_raw.index)
          .intersection(mv_m_raw.index))

print(f"\nISIN communs (avant filtre carbone) : {len(common)}")

# Exclure les firmes sans AUCUNE donnée CO2
has_co2 = co2_raw.loc[common].dropna(how='all').index
common  = common.intersection(has_co2)

print(f"✅ Univers final après filtre carbone : {len(common)} firmes")

# Appliquer le filtre final sur tous les datasets
static_cl  = static.loc[common]
prices_cl  = prices_clean.loc[common]
returns_cl = returns_clean.loc[common]
co2_cl     = co2_raw.loc[common]
rev_cl     = rev_raw.loc[common]
mv_m_cl    = mv_m_raw.loc[common]
mv_y_cl    = mv_y_raw.loc[mv_y_raw.index.isin(common)]

# ============================================================
# 9. VÉRIFICATIONS
# ============================================================

print("\n=== VÉRIFICATIONS ===")
print(f"Firmes avec 100% NaN returns  : {returns_cl.isna().all(axis=1).sum()}  (doit être 0)")
print(f"Firmes sans aucune donnée CO2 : {co2_cl.isna().all(axis=1).sum()}      (doit être 0)")
print(f"Cellules avec prix < 0        : {(prices_cl < 0).sum().sum()}          (doit être 0)")
print(f"Returns < -100%               : {(returns_cl < -1.0).sum().sum()}      (doit être 0)")

print(f"\nCO2 — couverture sur années récentes :")
for yr in [2015, 2018, 2021, 2023]:
    if yr in co2_cl.columns:
        n = co2_cl[yr].notna().sum()
        print(f"  {yr} : {n}/{len(co2_cl)} firmes avec données CO2")

print(f"\n=== RÉSUMÉ UNIVERS FINAL ===")
print(f"  Firmes          : {len(static_cl)}")
print(f"  Prix mensuels   : {prices_cl.shape}")
print(f"  Returns         : {returns_cl.shape}")
print(f"  CO2 (S1+S2)     : {co2_cl.shape}")
print(f"  Revenue         : {rev_cl.shape}")
print(f"  MV mensuel      : {mv_m_cl.shape}")
print(f"  MV annuel       : {mv_y_cl.shape}")

# ============================================================
# 10. SAUVEGARDE
# ============================================================

static_cl.to_csv(os.path.join(OUTPUT_DIR,  "Static_clean.csv"))
prices_cl.to_csv(os.path.join(OUTPUT_DIR,  "Prices_clean.csv"))
returns_cl.to_csv(os.path.join(OUTPUT_DIR, "Returns_clean.csv"))
co2_cl.to_csv(os.path.join(OUTPUT_DIR,     "CO2_clean.csv"))
rev_cl.to_csv(os.path.join(OUTPUT_DIR,     "Revenue_clean.csv"))
mv_m_cl.to_csv(os.path.join(OUTPUT_DIR,    "MV_monthly_clean.csv"))
mv_y_cl.to_csv(os.path.join(OUTPUT_DIR,    "MV_annual_clean.csv"))

print(f"\n✅ Tous les fichiers sauvegardés dans '{OUTPUT_DIR}/'")
for f in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / 1024
    print(f"  {f:<30} {size:>8.1f} KB")