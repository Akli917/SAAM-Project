import os
import pandas as pd
import numpy as np
from lib.data_util import clean_all
from lib.portfolio import (compute_returns, get_eligible_firms,
                           estimate_sigma, optimize_min_variance,
                           compute_yearly_perf)


def compute_vw_returns(returns_df, mv_df, eligible_firms, year_Y):
    """
    Portefeuille value-weighted sur l'univers éligible de l'année year_Y.
    Poids = cap_i,t / sum(cap_j,t) — rebalancé chaque mois.
    """
    dates = returns_df.columns[returns_df.columns.year == year_Y + 1]
    monthly = {}

    for date in dates:
        prev_dates = returns_df.columns[returns_df.columns < date]
        if len(prev_dates) == 0:
            continue
        prev = prev_dates[-1]
        if prev not in mv_df.columns:
            continue

        firms = [f for f in eligible_firms if f in mv_df.index]
        caps  = mv_df.loc[firms, prev].dropna()
        caps  = caps[caps > 0]
        if caps.sum() == 0:
            continue

        w     = caps / caps.sum()
        r_vec = returns_df.loc[w.index, date].fillna(0)
        monthly[date] = (w * r_vec).sum()

    return pd.Series(monthly)


def main():

    # =========================================================
    # 1. CHARGEMENT ET NETTOYAGE DES DONNÉES
    # =========================================================

    print("--- Chargement et nettoyage des données ---")
    static_cl, co2_cl, rev_cl, prices_cl, mv_m_cl, mv_y_cl = clean_all(region="AMER")
    returns_cl = compute_returns(prices_cl)

    print(f"✅ Univers initial : {len(static_cl)} firmes")
    print(f"   Returns : {returns_cl.shape}")

    # =========================================================
    # 2. BOUCLE DE REBALANCEMENT ANNUEL
    # =========================================================
    # Logique : décision prise à fin décembre Y
    #           portefeuille tenu pendant toute l'année Y+1
    #           fenêtre d'estimation : 10 ans jusqu'à fin Y
    # =========================================================

    YEARS_OOS = list(range(2013, 2025))

    mv_weights  = {}   # {year_Y: pd.Series(weights, index=firms)}
    vw_weights  = {}   # {year_Y: list of eligible firms}
    mv_perf     = []
    vw_perf     = []

    print("\n🔄 Démarrage du rebalancement annuel...")

    for Y in YEARS_OOS:

        # ── 2.1 Univers éligible à fin décembre Y ────────────────
        eligible = get_eligible_firms(
            returns_df = returns_cl,
            prices_df  = prices_cl,
            co2_df     = co2_cl,
            rev_df     = rev_cl,
            year_Y     = Y,
            min_obs    = 36
        )

        if len(eligible) < 2:
            print(f"  {Y} : pas assez de firmes éligibles ({len(eligible)}), skip")
            continue

        # ── 2.2 Estimation de Sigma sur la fenêtre glissante ─────
        Sigma = estimate_sigma(returns_cl, eligible, Y, window=10)

        # ── 2.3 Optimisation MV ──────────────────────────────────
        w_arr = optimize_min_variance(Sigma)
        w_mv  = pd.Series(w_arr, index=eligible)
        mv_weights[Y] = w_mv

        # ── 2.4 Stocker l'univers pour le VW ────────────────────
        vw_weights[Y] = eligible

        n_active = (w_mv > 1e-4).sum()
        print(f"  {Y} → {Y+1} : {len(eligible)} firmes éligibles | "
              f"{n_active} actives (w>0.01%) | max_w={w_mv.max():.4f}")

        # ── 2.5 Performance ex-post année Y+1 ───────────────────
        # MV : poids dérivent mois par mois (buy-and-hold intra-année)
        perf_mv = compute_yearly_perf(returns_cl, eligible, w_arr, Y)
        mv_perf.append(perf_mv)

        # VW : rebalancé chaque mois
        perf_vw = compute_vw_returns(returns_cl, mv_m_cl, eligible, Y)
        vw_perf.append(perf_vw)

    # =========================================================
    # 3. SYNTHÈSE DES RÉSULTATS
    # =========================================================

    ret_mv = pd.concat(mv_perf).sort_index()
    ret_vw = pd.concat(vw_perf).sort_index()

    # Performances cumulées (base 100)
    cum_mv = (1 + ret_mv).cumprod() * 100
    cum_vw = (1 + ret_vw).cumprod() * 100

    # ── Statistiques annualisées ──────────────────────────────
    rf = pd.read_excel(os.path.join("Data_2026", "Risk_Free_Rate_2025.xlsx"))
    rf.columns = ['YearMonth', 'RF_annual_pct']
    rf['date'] = (pd.to_datetime(rf['YearMonth'].astype(str), format='%Y%m')
                  + pd.offsets.MonthEnd(0))
    rf_monthly = rf.set_index('date')['RF_annual_pct'] / 100 / 12

    def perf_stats(r, label):
        rf_a = rf_monthly.reindex(r.index).fillna(rf_monthly.mean())
        ex   = r - rf_a
        return {
            'Portfolio'           : label,
            'Ann. Return (%)'     : round(r.mean() * 12 * 100, 2),
            'Ann. Volatility (%)' : round(r.std() * np.sqrt(12) * 100, 2),
            'Sharpe Ratio'        : round(ex.mean() / ex.std() * np.sqrt(12), 3),
            'Min Monthly Ret (%)' : round(r.min() * 100, 2),
            'Max Monthly Ret (%)' : round(r.max() * 100, 2),
            'N Months'            : len(r)
        }

    df_stats = pd.DataFrame([
        perf_stats(ret_mv, 'MV Portfolio  P(mv)_oos'),
        perf_stats(ret_vw, 'Value-Weighted Benchmark')
    ]).set_index('Portfolio')

    print("\n=== PERFORMANCE 2014–2025 ===")
    print(df_stats.to_string())

    # ── Historique des poids MV ───────────────────────────────
    df_weights = pd.DataFrame(mv_weights).fillna(0)
    df_weights = df_weights[(df_weights > 0).any(axis=1)]
    df_weights = df_weights.sort_values(
        by=df_weights.columns[-1], ascending=False
    )

    # =========================================================
    # 4. EXPORT EXCEL
    # =========================================================

    excel_path = os.path.join("Data_2026", "SAAM_Part1_Results.xlsx")
    print(f"\n💾 Export Excel : {excel_path}")

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:

        # Returns mensuels
        pd.DataFrame({
            'MV_Return' : ret_mv,
            'VW_Return' : ret_vw,
            'MV_Cumul'  : cum_mv,
            'VW_Cumul'  : cum_vw
        }).to_excel(writer, sheet_name='Monthly_Returns')

        # Statistiques
        df_stats.to_excel(writer, sheet_name='Summary_Stats')

        # Poids historiques
        df_weights.to_excel(writer, sheet_name='Weights_History')

        # Données nettoyées
        static_cl.to_excel(writer, sheet_name='Static')
        co2_cl.to_excel(writer, sheet_name='CO2')
        rev_cl.to_excel(writer, sheet_name='Revenue')
        prices_cl.to_excel(writer, sheet_name='Prices')
        returns_cl.to_excel(writer, sheet_name='Returns')

        # Ajustement largeur colonnes
        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            for col in ws.columns:
                max_len = max(
                    (len(str(cell.value)) for cell in col if cell.value),
                    default=10
                )
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 30)

    print(f"✅ PARTIE I TERMINÉE")
    print(f"   Performance finale MV : {cum_mv.iloc[-1]:.2f}")
    print(f"   Performance finale VW : {cum_vw.iloc[-1]:.2f}")
    print(f"   Fichier : {excel_path}")


if __name__ == "__main__":
    main()