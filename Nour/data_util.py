import os
import pandas as pd
import numpy as np

DATA_DIR = "Data_2026"


def load_static(region="AMER"):
    df = pd.read_excel(os.path.join(DATA_DIR, "Static_2025.xlsx"))
    df.columns = df.columns.str.strip()
    df = df[df['Region'] == region].copy()
    df = df.set_index('ISIN')
    print(f"✅ Static : {len(df)} firmes dans '{region}'")
    return df


def load_co2():
    s1 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_1_Y_2025.xlsx"), index_col='ISIN')
    s2 = pd.read_excel(os.path.join(DATA_DIR, "DS_CO2_SCOPE_2_Y_2025.xlsx"), index_col='ISIN')

    s1 = s1.select_dtypes(include=[np.number])
    s2 = s2.select_dtypes(include=[np.number])

    # Supprimer index NaN
    s1 = s1[s1.index.notna()]
    s2 = s2[s2.index.notna()]

    common_cols = s1.columns.intersection(s2.columns)
    s1 = s1[common_cols]
    s2 = s2[common_cols]

    co2 = s1.add(s2, fill_value=0)

    both_nan = s1.isna() & s2.isna()
    co2[both_nan] = np.nan

    before = len(co2)
    co2 = co2.dropna(how='all')
    print(f"   CO2 : {before - len(co2)} firmes supprimées (aucune donnée)")

    co2 = co2.ffill(axis=1)

    print(f"✅ CO2 (S1+S2) chargé : {co2.shape}")
    return co2


def load_revenue():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col='ISIN')
    df = df.select_dtypes(include=[np.number])
    
    # Supprimer index NaN
    df = df[df.index.notna()]
    
    # Supprimer firmes sans aucune donnée
    before = len(df)
    df = df.dropna(how='all')
    print(f"   Revenue : {before - len(df)} firmes supprimées (aucune donnée)")

    df = df.ffill(axis=1)
    print(f"✅ Revenue chargé : {df.shape}")
    return df


def load_mv_monthly():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_MV_T_USD_M_2025.xlsx"), index_col='ISIN')
    cols_to_drop = [c for c in df.columns if 'NAME' in str(c).upper()]
    df = df.drop(columns=cols_to_drop, errors='ignore')
    df = df.apply(pd.to_numeric, errors='coerce')
    df.columns = pd.to_datetime(df.columns, errors='coerce')
    df = df.loc[:, df.columns.notna()]

    before = len(df)
    df = df.dropna(how='all')
    print(f"   MV mensuel : {before - len(df)} firmes supprimées (aucune donnée)")

    print(f"✅ MV mensuel chargé : {df.shape}")
    return df


def load_mv_annual():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_MV_T_USD_Y_2025.xlsx"), index_col='ISIN')
    df = df.select_dtypes(include=[np.number])

    before = len(df)
    df = df.dropna(how='all')
    print(f"   MV annuel : {before - len(df)} firmes supprimées (aucune donnée)")

    print(f"✅ MV annuel chargé : {df.shape}")
    return df


def load_prices():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_RI_T_USD_M_2025.xlsx"), index_col='ISIN')
    cols_to_drop = [c for c in df.columns if 'NAME' in str(c).upper()]
    df = df.drop(columns=cols_to_drop, errors='ignore')
    df = df.apply(pd.to_numeric, errors='coerce')
    df.columns = pd.to_datetime(df.columns, errors='coerce')
    df = df.loc[:, df.columns.notna()]

    before = len(df)
    df = df.dropna(how='all')
    print(f"   Prix : {before - len(df)} firmes supprimées (aucune donnée)")

    def apply_delisting(row):
        last = row.last_valid_index()
        if last is None:
            return row
        after = row[row.index > last]
        if len(after) > 0:
            row = row.copy()
            row.iloc[row.index.get_loc(after.index[0])] = 0.0
        return row

    df = df.apply(apply_delisting, axis=1)

    low_mask = (df > 0) & (df < 0.5)
    print(f"   Prix < 0.5 remplacés : {low_mask.sum().sum()} cellules")
    df[low_mask] = np.nan

    print(f"✅ Prix mensuels chargés : {df.shape}")
    print(f"   Période : {df.columns[0].date()} → {df.columns[-1].date()}")
    return df


def clean_all(region="AMER"):
    print(f"\n--- Démarrage du nettoyage [{region}] ---")

    static = load_static(region)
    co2    = load_co2()
    rev    = load_revenue()
    prices = load_prices()
    mv_m   = load_mv_monthly()
    mv_y   = load_mv_annual()

    print(f"CA dans static  : {'CA0585861085' in static.index}")
    print(f"CA dans co2     : {'CA0585861085' in co2.index}")
    print(f"CA dans rev     : {'CA0585861085' in rev.index}")
    print(f"CA dans prices  : {'CA0585861085' in prices.index}")
    print(f"CA dans mv_m    : {'CA0585861085' in mv_m.index}")

    # ── 1ère intersection : firmes présentes dans tous les datasets ──
    # rev.index n'a déjà plus les 7 firmes sans revenue (dropna dans load_revenue)
    # donc ces firmes sont naturellement exclues ici
    common = (static.index
              .intersection(prices.index)
              .intersection(co2.index)
              .intersection(rev.index)
              .intersection(mv_m.index))

    print(f"\n📊 ISIN communs (avant filtre carbone) : {len(common)}")

    # ── Exclure firmes sans AUCUNE donnée CO2 ────────────────────
    has_co2 = co2.loc[common].dropna(how='all').index
    common  = common.intersection(has_co2)

    print(f"✅ Univers après filtre carbone : {len(common)} firmes")

    # ── Appliquer le filtre sur tous les datasets ─────────────────
    static_cl = static.loc[common]
    prices_cl = prices.loc[common]
    co2_cl    = co2.loc[common]
    rev_cl    = rev.loc[common]
    mv_m_cl   = mv_m.loc[mv_m.index.isin(common)]
    mv_y_cl   = mv_y.loc[mv_y.index.isin(common)]

    # ── 2ème intersection : garantir aucune ligne vide dans l'export ──
    # Nécessaire car prices.loc[common] peut contenir des firmes
    # dont rev n'a pas de données (Revenue 100% NaN dans les données brutes)
    # Ce 2ème filtre assure que ce qui est exporté = ce qui est utilisé
    common_final = (static_cl.index
                    .intersection(co2_cl.dropna(how='all').index)
                    .intersection(rev_cl.dropna(how='all').index)
                    .intersection(prices_cl.dropna(how='all').index))

    if len(common_final) < len(common):
        print(f"   2ème filtre : {len(common) - len(common_final)} firmes "
              f"supplémentaires supprimées (lignes vides résiduelles)")
        
    problematic = ['CA0585861085', 'CA09228F1036', 'CA11271J1075', 
               'CA6979001089', 'CA74935Q1072', 'CA8676EP1086', 'US69047Q1022']
    for isin in problematic:
        print(f"{isin} dans common : {isin in common}")

    static_cl = static_cl.loc[common_final]
    prices_cl = prices_cl.loc[common_final]
    co2_cl    = co2_cl.loc[common_final]
    rev_cl    = rev_cl.loc[common_final]
    mv_m_cl   = mv_m_cl.loc[mv_m_cl.index.isin(common_final)]
    mv_y_cl   = mv_y_cl.loc[mv_y_cl.index.isin(common_final)]

    # ── Vérifications ─────────────────────────────────────────────
    print("\n=== VÉRIFICATIONS ===")
    print(f"  Prix < 0              : {(prices_cl < 0).sum().sum()}          (doit être 0)")
    print(f"  Firmes sans CO2       : {co2_cl.isna().all(axis=1).sum()}       (doit être 0)")
    print(f"  Firmes sans Revenue   : {rev_cl.isna().all(axis=1).sum()}       (doit être 0)")
    print(f"  Firmes sans Prix      : {prices_cl.isna().all(axis=1).sum()}    (doit être 0)")
    print(f"  Firmes sans MV mens.  : {mv_m_cl.isna().all(axis=1).sum()}      (doit être 0)")

    print("\n=== RÉSUMÉ ===")
    print(f"  Firmes     : {len(static_cl)}")
    print(f"  Prix       : {prices_cl.shape}")
    print(f"  CO2        : {co2_cl.shape}")
    print(f"  Revenue    : {rev_cl.shape}")
    print(f"  MV mensuel : {mv_m_cl.shape}")
    print(f"  MV annuel  : {mv_y_cl.shape}")

    return static_cl, co2_cl, rev_cl, prices_cl, mv_m_cl, mv_y_cl
