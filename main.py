import os
import pandas as pd
import numpy as np
from lib.data_util import clean_all
from lib.portfolio import compute_returns, get_initialization_moments, optimize_min_variance

def main():
    # --- 1. NETTOYAGE ET RENDEMENTS (SECTION 1) ---
    df_static, df_CO2, df_rev, df_prices = clean_all(region="AMER")
    df_returns = compute_returns(df_prices)
    
    # --- 2. BOUCLE DE REBALANCEMENT ANNUEL (SECTION 2.2) ---
    years = range(2014, 2026) # De 2014 à 2025
    all_weights = {}
    portfolio_returns = []
    
    print("\n🔄 Démarrage du rebalancement annuel (Backtest)...")

    for year in years:
        # Fenêtre glissante de 10 ans pour l'estimation du risque
        start_est, end_est = year - 10, year - 1
        
        # On calcule Sigma sur le passé
        _, sigma = get_initialization_moments(df_returns, start_year=start_est, end_year=end_est)
        
        # Optimisation des poids pour l'année à venir
        weights = optimize_min_variance(sigma)
        weights_series = pd.Series(weights, index=sigma.index)
        all_weights[year] = weights_series
        
        # Calcul de la performance réalisée pendant cette année
        year_ret_data = df_returns.loc[sigma.index, df_returns.columns.year == year]
        monthly_perf = year_ret_data.T.dot(weights_series)
        portfolio_returns.append(monthly_perf)
        
        print(f"📅 Fin {end_est} -> Poids fixés pour {year} ({len(weights_series[weights_series > 1e-4])} titres)")

    # --- # --- 3. SYNTHÈSE DES RÉSULTATS ---
    df_port_perf = pd.concat(portfolio_returns)
    df_cum_perf = (1 + df_port_perf).cumprod() * 100
    
    # On crée le tableau historique des poids
    df_all_weights = pd.DataFrame(all_weights)
    
    # --- NETTOYAGE DES POIDS POUR LA LISIBILITÉ ---
    # 1. On remplace les NaN par 0
    df_all_weights = df_all_weights.fillna(0)
    # 2. On ne garde que les ISIN qui ont eu un poids > 0 à un moment donné
    df_all_weights = df_all_weights[(df_all_weights > 0).any(axis=1)]
    # 3. On trie par le poids de la dernière année pour voir les boîtes actuelles en haut
    df_all_weights = df_all_weights.sort_values(by=2025, ascending=False)

    # --- 4. EXPORT EXCEL ---
    data_dict = {
        "Monthly_Perf": df_port_perf.to_frame("Return"),
        "Cumulative_Perf": df_cum_perf.to_frame("Value_Base_100"),
        "Weights_Timeline": df_all_weights,  # Ton nouvel onglet propre
        "Static": df_static,
        "CO2": df_CO2,
        "Revenue": df_rev,
        "Prices": df_prices
    }
    
    # --- 4. EXPORT EXCEL UNIQUE (TOUS LES ONGLETS) ---
    data_dict = {
        "Monthly_Perf": df_port_perf.to_frame("Return"),
        "Cumulative_Perf": df_cum_perf.to_frame("Value_Base_100"),
        "Weights_History": df_all_weights,
        "Static": df_static,
        "CO2": df_CO2,
        "Revenue": df_rev,
        "Prices": df_prices,
        "Returns": df_returns
    }
    
    excel_path = os.path.join("Data_2026", "SAAM_Final_Part_I.xlsx")
    print(f"\n💾 Génération de l'Excel final avec colonnes uniformisées...")

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        for sheet_name, df in data_dict.items():
            df.to_excel(writer, sheet_name=sheet_name)
            
            # Ajustement automatique et uniforme des colonnes
            worksheet = writer.sheets[sheet_name]
            global_max_width = 0
            # On check les 50 premières lignes pour la vitesse
            for row in worksheet.iter_rows(max_row=50):
                for cell in row:
                    if cell.value:
                        global_max_width = max(global_max_width, len(str(cell.value)))
            
            unified_width = min(global_max_width + 3, 30)
            for col in worksheet.columns:
                worksheet.column_dimensions[col[0].column_letter].width = unified_width

    print(f"\n✅ PARTIE I TERMINÉE !")
    print(f"📊 Performance finale au 31/12/2025 : {df_cum_perf.iloc[-1]:.2f}")
    print(f"📁 Fichier : {excel_path}")

if __name__ == "__main__":
    main()