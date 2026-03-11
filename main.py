import os
import pandas as pd
from lib.data_util import clean_all
from lib.portfolio import compute_returns, get_initialization_moments, optimize_min_variance

def main():
    # --- 1. NETTOYAGE ET CHARGEMENT ---
    df_static, df_CO2, df_rev, df_prices = clean_all(region="AMER")
    
    # --- 2. CALCUL DES RENDEMENTS ---
    print("\n📈 Calcul des rendements mensuels...")
    df_returns = compute_returns(df_prices)
    
    # --- 3. OPTIMISATION MINIMUM VARIANCE (INIT 2004-2013) ---
    print("⚖️ Calcul du portefeuille Minimum Variance initial (Période 2004-2013)...")
    
    # On récupère la matrice de covariance sur la période d'initialisation
    _, sigma_init = get_initialization_moments(df_returns)
    
    # On lance l'optimisation pour trouver les poids alpha
    weights = optimize_min_variance(sigma_init)
    
    # On crée une Series propre pour les poids
    df_weights = pd.Series(weights, index=sigma_init.index, name="Weight").to_frame()
    # On ne garde que ceux qui ont un poids significatif pour la lecture
    df_active_weights = df_weights[df_weights["Weight"] > 0.0001].sort_values(by="Weight", ascending=False)
    
    # --- 4. ORGANISATION DES ONGLETS POUR L'EXCEL ---
    data_dict = {
        "Static": df_static,
        "CO2_Emissions": df_CO2,
        "Revenue": df_rev,
        "Prices_RI": df_prices,
        "Returns": df_returns,
        "MinVar_Weights_2013": df_active_weights # Nouvel onglet pour tes résultats
    }
    
    # --- 5. EXPORT EXCEL UNIQUE AVEC LARGEUR UNIFORME ---
    excel_path = os.path.join("Data_2026", "SAAM_Cleaned_Data.xlsx")
    print(f"💾 Génération de l'Excel final : {excel_path}...")

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        for sheet_name, df in data_dict.items():
            df.to_excel(writer, sheet_name=sheet_name)
            
            # Ajustement uniforme des colonnes
            worksheet = writer.sheets[sheet_name]
            global_max_width = 0
            for row in worksheet.iter_rows(min_row=1, max_row=min(worksheet.max_row, 100)):
                for cell in row:
                    if cell.value:
                        length = len(str(cell.value))
                        if length > global_max_width:
                            global_max_width = length
            
            unified_width = min(global_max_width + 3, 30)
            for col in worksheet.columns:
                worksheet.column_dimensions[col[0].column_letter].width = unified_width

    print(f"\n✅ Terminé !")
    print(f"📊 Univers final : {len(df_static)} entreprises.")
    print(f"🎯 Nombre de titres sélectionnés dans le portefeuille : {len(df_active_weights)}")

if __name__ == "__main__":
    main()