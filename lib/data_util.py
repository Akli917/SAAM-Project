# lib/data_util.py

import pandas as pd
import os

DATA_DIR = "Data_2026"  # dossier où sont stockées toutes les données

# --------------------------
# Fonction utilitaire pour forcer les colonnes en float
# --------------------------
def force_numeric(df):
    """
    Convertit toutes les colonnes numériques en float.
    Nécessaire pour éviter les TypeError lors des opérations (ex: addition Scope1+Scope2)
    """
    return df.apply(pd.to_numeric, errors='coerce')


# --------------------------
# Chargement du fichier Static
# --------------------------
def load_static(region="North America"):
    """
    Charge le fichier Static et filtre selon la région assignée.
    """
    path = os.path.join(DATA_DIR, "Static_2025.xlsx")
    df_static = pd.read_excel(path)
    # On garde seulement la zone géographique de notre groupe
    df_static = df_static[df_static['Region'] == region]
    return df_static


# --------------------------
# Chargement et nettoyage des données CO2 Scope1 + Scope2
# --------------------------
def load_CO2():
    """
    Charge Scope1 et Scope2, les additionne, et forward-fill les NaN.
    Convertit tout en float.
    """
    path1 = os.path.join(DATA_DIR, "DS_CO2_SCOPE_1_Y_2025.xlsx")
    path2 = os.path.join(DATA_DIR, "DS_CO2_SCOPE_2_Y_2025.xlsx")
    
    scope1 = pd.read_excel(path1, index_col=0)
    scope2 = pd.read_excel(path2, index_col=0)
    
    # Conversion en float
    scope1 = force_numeric(scope1)
    scope2 = force_numeric(scope2)
    
    # Addition Scope1 + Scope2 (fill missing with 0)
    df_CO2 = scope1.add(scope2, fill_value=0)
    
    # Forward-fill pour les missing values dans le temps (entre 2 années)
    df_CO2 = df_CO2.ffill(axis=1)
    
    return df_CO2


# --------------------------
# Chargement et nettoyage des Revenues
# --------------------------
def load_rev():
    """
    Charge le fichier Revenues (en milliers USD), convertit en millions USD et forward-fill.
    """
    path = os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx")
    rev = pd.read_excel(path, index_col=0)
    
    rev = force_numeric(rev)
    rev = (rev / 1000).ffill(axis=1)  # milliers → millions, forward-fill
    
    return rev


# --------------------------
# Chargement et nettoyage des prix / total return index
# --------------------------
def load_prices():
    """
    Charge le total return index (mensuel), forward-fill, supprime les prix <0.5 comme missing
    """
    path = os.path.join(DATA_DIR, "DS_RI_T_USD_M_2025.xlsx")
    prices = pd.read_excel(path, index_col=0)
    
    # Conversion float
    prices = force_numeric(prices)
    
    # Traitement low prices (<0.5) → NaN
    prices[prices < 0.5] = pd.NA
    
    # Forward-fill missing values entre 2 colonnes
    prices = prices.ffill(axis=1)
    
    # Conversion des colonnes en datetime pour faciliter slicing
    prices.columns = pd.to_datetime(prices.columns, errors='coerce')
    
    return prices


# --------------------------
# Filtrage des firmes avec prix stales
# --------------------------
def filter_stale_prices(prices_df, threshold=0.5, start_year=2004, end_year=2013):
    """
    Exclut les firmes dont >50% des retours mensuels sont = 0 sur la fenêtre 10 ans.
    """
    # Sélection des colonnes dans la fenêtre de 10 ans
    mask = (prices_df.columns.year >= start_year) & (prices_df.columns.year <= end_year)
    prices_window = prices_df.loc[:, mask]
    
    # Calcul des retours mensuels
    returns = prices_window.pct_change(axis=1)
    
    # Proportion de retours nuls
    prop_zero = (returns == 0).sum(axis=1) / returns.shape[1]
    
    # Filtre : garder firmes avec proportion ≤ threshold
    filtered = prices_df.loc[prop_zero <= threshold, :]
    return filtered


# --------------------------
# Fonction qui nettoie et renvoie tout
# --------------------------
def clean_all(region="North America"):
    """
    Charge et nettoie toutes les données pour la Partie 1.
    Retourne :
    df_static, df_CO2, df_rev, df_prices
    """
    print("🚀 Début nettoyage des données Partie 1")
    
    df_static = load_static(region)
    df_CO2 = load_CO2()
    df_rev = load_rev()
    df_prices = load_prices()
    
    # Filtrage des firmes avec prix stales
    df_prices_filtered = filter_stale_prices(df_prices)
    
    # On ne garde dans df_static que les firmes qui ont un prix valide après filtrage
    df_static_filtered = df_static[df_static['ISIN'].isin(df_prices_filtered.index)]
    
    # On filtre également CO2 et rev pour avoir exactement le même set d'ISINs
    df_CO2_filtered = df_CO2.loc[df_static_filtered['ISIN'], :]
    df_rev_filtered = df_rev.loc[df_static_filtered['ISIN'], :]
    
    print("✅ Nettoyage terminé")
    return df_static_filtered, df_CO2_filtered, df_rev_filtered, df_prices_filtered