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

    common_cols = s1.columns.intersection(s2.columns)
    s1 = s1[common_cols]
    s2 = s2[common_cols]

    # S1 + S2 : si un seul est NaN on garde l'autre
    co2 = s1.add(s2, fill_value=0)

    # Si les DEUX sont NaN → total reste NaN
    both_nan = s1.isna() & s2.isna()
    co2[both_nan] = np.nan

    # Supprimer les firmes sans AUCUNE donnée CO2
    # (erreurs Datastream $$ER: converties en NaN par select_dtypes)
    before = len(co2)
    co2 = co2.dropna(how='all')
    print(f"   CO2 : {before - len(co2)} firmes supprimées (aucune donnée)")

    # Forward-fill : trou au milieu → valeur année précédente
    co2 = co2.ffill(axis=1)

    print(f"✅ CO2 (S1+S2) chargé : {co2.shape}")
    return co2


def load_revenue():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_REV_Y_2025.xlsx"), index_col='ISIN')
    df = df.select_dtypes(include=[np.number])

    # Supprimer les firmes sans AUCUNE donnée revenue
    # (erreurs Datastream $$ER: converties en NaN par select_dtypes)
    # Sans revenue on ne peut pas calculer l'intensité carbone CI = CO2 / Revenue
    before = len(df)
    df = df.dropna(how='all')
    print(f"   Revenue : {before - len(df)} firmes supprimées (aucune donnée)")

    # Forward-fill : trou au milieu → valeur année précédente
    df = df.ffill(axis=1)

    # ⚠️ Unités originales conservées (milliers USD)
    # La conversion en millions se fait au moment du calcul
    # de l'intensité carbone (Partie II) : Rev / 1000
    print(f"✅ Revenue chargé : {df.shape}")
    return df


def load_mv_monthly():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_MV_T_USD_M_2025.xlsx"), index_col='ISIN')
    cols_to_drop = [c for c in df.columns if 'NAME' in str(c).upper()]
    df = df.drop(columns=cols_to_drop, errors='ignore')
    df = df.apply(pd.to_numeric, errors='coerce')
    df.columns = pd.to_datetime(df.columns, errors='coerce')
    df = df.loc[:, df.columns.notna()]

    # Supprimer les firmes sans aucune donnée MV
    before = len(df)
    df = df.dropna(how='all')
    print(f"   MV mensuel : {before - len(df)} firmes supprimées (aucune donnée)")

    print(f"✅ MV mensuel chargé : {df.shape}")
    return df


def load_mv_annual():
    df = pd.read_excel(os.path.join(DATA_DIR, "DS_MV_T_USD_Y_2025.xlsx"), index_col='ISIN')
    df = df.select_dtypes(include=[np.number])

    # Supprimer les firmes sans aucune donnée MV annuelle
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

    # Supprimer les firmes sans AUCUN prix
    # (ligne entière manquante → firme introuvable dans Datastream)
    before = len(df)
    df = df.dropna(how='all')
    print(f"   Prix : {before - len(df)} firmes supprimées (aucune donnée)")

    # ── Délisting : prix = 0 à la 1ère NaN après le dernier prix valide ──
    # Fait AVANT le filtre low price pour que le 0 soit posé en premier.
    # On utilise (df > 0) dans le low price mask pour préserver ce 0.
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

    # ── Prix < 0.5 → NaN ─────────────────────────────────────────
    # Strictement > 0 pour préserver le 0 du délisting ci-dessus
    low_mask = (df > 0) & (df < 0.5)
    print(f"   Prix < 0.5 remplacés : {low_mask.sum().sum()} cellules")
    df[low_mask] = np.nan

    # ⚠️ PAS de ffill sur les prix
    # - Trous au milieu → NaN volontaire, return NaN ce mois-là
    # - Trous à la fin  → délisting déjà traité ci-dessus

    print(f"✅ Prix mensuels chargés : {df.shape}")
    print(f"   Période : {df.columns[0].date()} → {df.columns[-1].date()}")
    return df


def clean_all(region="AMER"):
    """
    Charge et nettoie tous les datasets.
    Retourne les DataFrames filtrés sur l'univers commun AMER
    avec au moins une donnée CO2.
    """
    print(f"\n--- Démarrage du nettoyage [{region}] ---")

    static = load_static(region)
    co2    = load_co2()
    rev    = load_revenue()
    prices = load_prices()
    mv_m   = load_mv_monthly()
    mv_y   = load_mv_annual()

    # ── Intersection : firmes présentes dans tous les datasets ───
    # Supprime automatiquement les firmes dont la ligne entière
    # est manquante dans n'importe quel fichier
    common = (static.index
              .intersection(prices.index)
              .intersection(co2.index)
              .intersection(rev.index)
              .intersection(mv_m.index))

    print(f"\n📊 ISIN communs (avant filtre carbone) : {len(common)}")

    # ── Exclure firmes sans AUCUNE donnée CO2 ────────────────────
    has_co2 = co2.loc[common].dropna(how='all').index
    common  = common.intersection(has_co2)

    print(f"✅ Univers final après filtre carbone : {len(common)} firmes")

    # ── Appliquer le filtre sur tous les datasets ─────────────────
    static_cl = static.loc[common]
    prices_cl = prices.loc[common]
    co2_cl    = co2.loc[common]
    rev_cl    = rev.loc[common]
    mv_m_cl   = mv_m.loc[mv_m.index.isin(common)]
    mv_y_cl   = mv_y.loc[mv_y.index.isin(common)]

    # ── Vérifications ─────────────────────────────────────────────
    print("\n=== VÉRIFICATIONS ===")
    print(f"  Prix < 0                    : {(prices_cl < 0).sum().sum()}          (doit être 0)")
    print(f"  Firmes sans CO2             : {co2_cl.isna().all(axis=1).sum()}       (doit être 0)")
    print(f"  Firmes sans Revenue         : {rev_cl.isna().all(axis=1).sum()}       (doit être 0)")
    print(f"  Firmes sans Prix            : {prices_cl.isna().all(axis=1).sum()}    (doit être 0)")
    print(f"  Firmes sans MV mensuel      : {mv_m_cl.isna().all(axis=1).sum()}      (doit être 0)")

    print("\n=== RÉSUMÉ ===")
    print(f"  Firmes     : {len(static_cl)}")
    print(f"  Prix       : {prices_cl.shape}")
    print(f"  CO2        : {co2_cl.shape}")
    print(f"  Revenue    : {rev_cl.shape}")
    print(f"  MV mensuel : {mv_m_cl.shape}")
    print(f"  MV annuel  : {mv_y_cl.shape}")

    return static_cl, co2_cl, rev_cl, prices_cl, mv_m_cl, mv_y_cl