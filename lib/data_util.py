import pandas as pd
import os
import numpy as np

DATA_DIR = "Data_2026"

def load_static(region="AMER"):
    path = os.path.join(DATA_DIR, "Static_2025.xlsx")
    df = pd.read_excel(path)
    df.columns = df.columns.str.strip()
    
    initial_count = len(df)
    df = df[df['Region'] == region]
    
    print(f"📊 [Filtre Région] : {initial_count} total -> {len(df)} dans '{region}'")
    return df.set_index('ISIN')

def load_CO2():
    s1 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_1_Y_2025.xlsx"), index_col='ISIN')
    s2 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_2_Y_2025.xlsx"), index_col='ISIN')
    s1 = s1.select_dtypes(include=[np.number])
    s2 = s2.select_dtypes(include=[np.number])
    
    df_CO2 = s1.add(s2, fill_value=0)
    # Règle : utiliser la valeur précédente si manquant [cite: 47]
    return df_CO2.ffill(axis=1)

def load_rev():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col='ISIN')
    df = df.select_dtypes(include=[np.number])
    # Conversion milliers -> millions [cite: 133]
    df = df / 1000
    return df.ffill(axis=1)

def load_prices():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_RI_T_USD_M_2025.xlsx"), index_col='ISIN')
    cols_to_drop = [c for c in df.columns if 'NAME' in str(c).upper()]
    df = df.drop(columns=cols_to_drop)
    df = df.apply(pd.to_numeric, errors='coerce')
    df.columns = pd.to_datetime(df.columns, errors='coerce')
    df = df.loc[:, df.columns.notna()]
    
    # Règle : traiter prix < 0.5 comme manquants [cite: 73]
    df[df < 0.5] = np.nan
    return df.ffill(axis=1)

def filter_stale_prices(prices_df, threshold=0.5, start_year=2004, end_year=2013):
    mask = (prices_df.columns.year >= start_year) & (prices_df.columns.year <= end_year)
    window = prices_df.loc[:, mask]
    
    if window.empty:
        return prices_df
        
    returns = window.pct_change(axis=1, fill_method=None)
    # Règle : proportion de mois avec retour = 0 [cite: 80]
    prop_zero = (returns == 0).sum(axis=1) / returns.shape[1]
    
    filtered_df = prices_df.loc[prop_zero <= threshold]
    print(f"📊 [Filtre Liquidité] : {len(prices_df)} entreprises -> {len(filtered_df)} (Stale prices < {threshold*100}%)")
    return filtered_df

def clean_all(region="AMER"):
    print(f"--- Démarrage du nettoyage (Période d'initialisation : 2004-2013) ---")
    
    static = load_static(region)
    co2 = load_CO2()
    rev = load_rev()
    prices = load_prices()
    
    # 1. Intersection (Données communes)
    common_isins = static.index.intersection(prices.index)\
                               .intersection(co2.index)\
                               .intersection(rev.index)
    print(f"📊 [Intersection] : {len(common_isins)} entreprises présentes dans tous les fichiers")
    
    # 2. Données carbone obligatoires 
    # Supprimer les ISIN qui n'ont AUCUNE donnée carbone sur toute la période
    has_carbon_df = co2.loc[common_isins].dropna(how='all')
    print(f"📊 [Filtre Carbone] : {len(common_isins)} -> {len(has_carbon_df)} avec au moins une donnée CO2")
    
    # 3. Liquidité
    prices_filtered = filter_stale_prices(prices.loc[has_carbon_df.index])
    final_isins = prices_filtered.index
    
    print(f"✅ Nettoyage terminé. Univers final : {len(final_isins)} entreprises.")
    
    # Export Excel multi-onglets pour tes vérifs
    output_path = os.path.join(DATA_DIR, "cleaned", "SAAM_Data_Cleaned.xlsx")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        static.loc[final_isins].to_excel(writer, sheet_name='Static')
        co2.loc[final_isins].to_excel(writer, sheet_name='CO2_Emissions')
        rev.loc[final_isins].to_excel(writer, sheet_name='Revenues')
        prices_filtered.to_excel(writer, sheet_name='Prices_RI')
    
    return static.loc[final_isins], co2.loc[final_isins], rev.loc[final_isins], prices_filtered

    