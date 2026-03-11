import pandas as pd
import numpy as np
from scipy.optimize import minimize

def compute_returns(prices_df):
    """
    Calcule les rendements mensuels simples avec gestion du delisting.
    Formule : R_t = (P_t / P_{t-1}) - 1
    """
    # 1. Calcul standard des variations en pourcentage
    returns = prices_df.pct_change(axis=1, fill_method=None)
    
    # 2. Gestion du Delisting (-100%) selon l'énoncé
    # Si le prix existait au mois t-1 mais est NaN au mois t
    was_listed = prices_df.shift(1, axis=1).notna()
    is_missing = prices_df.isna()
    
    # On applique la perte totale (-1.0 = -100%)
    returns[was_listed & is_missing] = -1.0
    
    return returns

def get_initialization_moments(returns_df, start_year=2004, end_year=2013):
    mask = (returns_df.columns.year >= start_year) & (returns_df.columns.year <= end_year)
    window = returns_df.loc[:, mask]
    
    # Étape CRUCIALE : On ne garde que les entreprises qui ont 
    # des données sur TOUTE la fenêtre (ou presque)
    # On supprime les lignes qui ont trop de NaNs
    window = window.dropna(thresh=int(window.shape[1] * 0.8)) # 80% de données requises
    
    sigma = window.T.cov()
    
    # Si après cov(), il reste des NaNs (titres qui ne cotent plus)
    sigma = sigma.dropna(axis=0, how='all').dropna(axis=1, how='all')
    sigma = sigma.fillna(0) # Sécurité ultime
    
    return None, sigma

def optimize_min_variance(sigma):
    """
    Trouve les poids du portefeuille Minimum Variance via SLSQP.
    Contraintes : Somme des poids = 1, Long-only (w >= 0).
    """
    n = len(sigma)
    # 1. Poids initiaux (équirépartis : 1/N)
    init_guess = np.repeat(1/n, n)
    
    # 2. Fonction objectif : Variance du portefeuille (w' * Sigma * w)
    def portfolio_variance(weights):
        return weights.T @ sigma @ weights

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for _ in range(n))

    # On ajoute 'tol' pour être moins rigide sur la précision extrême
    result = minimize(portfolio_variance, init_guess, 
                      method='SLSQP', 
                      bounds=bounds, 
                      constraints=constraints,
                      tol=1e-6, 
                      options={'maxiter': 1000})

    if not result.success:
        # Si ça échoue encore, on renvoie l'Equi-Poids par défaut pour ne pas crash
        print(f"⚠️ Warning: L'optimisation a échoué ({result.message}). Passage en Equi-poids.")
        return np.repeat(1/n, n)

    # 3. Contraintes : La somme des poids doit être égale à 1
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    
    # 4. Bornes : Chaque poids entre 0 et 1 (pas de vente à découvert)
    bounds = tuple((0, 1) for _ in range(n))

    # 5. Optimisation numérique
    result = minimize(portfolio_variance, init_guess, 
                      method='SLSQP', 
                      bounds=bounds, 
                      constraints=constraints)

    if not result.success:
        # Si ça crash ici, c'est souvent que la matrice Sigma est mal formée
        raise ValueError("L'optimisation n'a pas convergé : " + result.message)

    return result.x