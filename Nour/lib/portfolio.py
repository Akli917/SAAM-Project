import pandas as pd
import numpy as np
from scipy.optimize import minimize


def compute_returns(prices_df):
    """
    Returns simples mensuels : R_t = P_t / P_{t-1} - 1
    Le délisting est traité en amont dans load_prices() via apply_delisting().
    Ici on se contente du pct_change + clip à -100%.
    """
    returns = prices_df.pct_change(axis=1, fill_method=None)
    returns = returns.clip(lower=-1.0)
    return returns


def get_stale_firms(returns_df, year_Y, window=10, threshold=0.50):
    """
    Retourne les firmes avec trop de returns = 0
    sur la fenêtre glissante de 10 ans précédant year_Y.
    Appelé à chaque année dans la boucle d'allocation.
    """
    start = year_Y - window + 1
    mask  = ((returns_df.columns.year >= start) &
             (returns_df.columns.year <= year_Y))
    window_ret = returns_df.loc[:, mask]

    if window_ret.empty:
        return pd.Index([])

    prop_zero = (window_ret == 0).sum(axis=1) / window_ret.shape[1]
    return prop_zero[prop_zero > threshold].index


def get_eligible_firms(returns_df, prices_df, co2_df, rev_df,
                       year_Y, min_obs=36):
    """
    Retourne les firmes éligibles à l'investissement à fin décembre year_Y.
    Critères :
      1. Prix disponible et > 0 à fin décembre year_Y
      2. Au moins min_obs observations de returns sur la fenêtre d'estimation
      3. Pas stale (proportion de returns = 0 <= 50%)
      4. Données CO2 et Revenue disponibles pour year_Y
    """
    # 1. Prix disponible à fin décembre year_Y
    dec_cols = prices_df.columns[prices_df.columns.year == year_Y]
    if len(dec_cols) == 0:
        return pd.Index([])
    dec_col = dec_cols[-1]
    has_price = prices_df[dec_col].dropna()
    has_price = has_price[has_price > 0].index

    # 2. Suffisamment d'observations de returns
    start = year_Y - 9
    mask  = ((returns_df.columns.year >= start) &
             (returns_df.columns.year <= year_Y))
    ret_window = returns_df.loc[:, mask]
    enough_obs = ret_window.notna().sum(axis=1)
    enough_obs = enough_obs[enough_obs >= min_obs].index

    # 3. Pas stale
    stale = get_stale_firms(returns_df, year_Y)

    # 4. Données CO2 et Revenue
    has_co2 = pd.Index([])
    if year_Y in co2_df.columns:
        has_co2 = co2_df[year_Y].dropna().index

    has_rev = pd.Index([])
    if year_Y in rev_df.columns:
        has_rev = rev_df[year_Y].dropna()
        has_rev = has_rev[has_rev > 0].index

    # Intersection de tous les critères
    eligible = (has_price
                .intersection(enough_obs)
                .intersection(has_co2)
                .intersection(has_rev)
                .difference(stale))

    return eligible


def estimate_sigma(returns_df, firms, year_Y, window=10):
    """
    Estime la matrice de covariance sur la fenêtre de 10 ans
    précédant year_Y pour les firmes éligibles.
    Formule du cours : Sigma = (1/T) * sum (R_t - mu)(R_t - mu)'
    (diviseur T, pas T-1 comme np.cov par défaut)
    """
    start = year_Y - window + 1
    mask  = ((returns_df.columns.year >= start) &
             (returns_df.columns.year <= year_Y))
    R = returns_df.loc[firms, mask].fillna(0).values  # shape (N, T)

    T = R.shape[1]
    mu = R.mean(axis=1, keepdims=True)        # (N, 1)
    R_centered = R - mu                        # (N, T)
    Sigma = (R_centered @ R_centered.T) / T   # (N, N)
    Sigma += np.eye(len(firms)) * 1e-8         # régularisation

    return Sigma


def optimize_min_variance(Sigma):
    """
    Long-only minimum variance : min w'Σw  s.t.  sum(w)=1, w>=0.
    Retourne les poids optimaux en array numpy.
    """
    N  = Sigma.shape[0]
    w0 = np.ones(N) / N

    result = minimize(
        lambda w: w @ Sigma @ w,
        w0,
        method='SLSQP',
        bounds=[(0, 1)] * N,
        constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}],
        options={'ftol': 1e-12, 'maxiter': 1000}
    )

    if not result.success:
        print(f"⚠️ Optimisation non convergée — poids égaux utilisés")
        return w0

    w = np.maximum(result.x, 0)
    return w / w.sum()


def compute_yearly_perf(returns_df, firms, weights_arr, year_Y):
    """
    Calcule les returns mensuels ex-post pour l'année year_Y + 1.
    Les poids sont fixés à fin décembre year_Y et dérivent ensuite
    mois par mois (buy-and-hold intra-année).

    Formule drift : αi,t+1 = αi,t * (1 + Ri,t) / (1 + Rp,t)
    """
    dates = returns_df.columns[returns_df.columns.year == year_Y + 1]
    w     = weights_arr.copy()
    monthly = {}

    for k, date in enumerate(dates):
        r_vec = returns_df.loc[firms, date].fillna(0).values
        rp    = w @ r_vec
        monthly[date] = rp

        # Dérive des poids
        if k < len(dates) - 1:
            w_new = w * (1 + r_vec)
            s     = w_new.sum()
            w     = w_new / s if s > 0 else w

    return pd.Series(monthly)