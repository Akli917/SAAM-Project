import os
import pandas as pd
from lib.data_util import clean_all

def main():
    # 1. Nettoyage (North America = "AMER") [cite: 87, 95]
    df_static, df_CO2, df_rev, df_prices = clean_all(region="AMER")
    
    # 2. Sauvegarde des CSV (pour la performance du code)
    output_dir = os.path.join("Data_2026", "cleaned")
    os.makedirs(output_dir, exist_ok=True)
    
    data_dict = {
        "Static": df_static,
        "CO2": df_CO2,
        "Revenue": df_rev,
        "Prices": df_prices
    }
    
    for name, df in data_dict.items():
        df.to_csv(os.path.join(output_dir, f"{name}_clean.csv"))
    
    # 3. CONVERSION EXCEL PROPRE (Multi-onglets)
    excel_path = os.path.join("Data_2026", "SAAM_Cleaned_Data.xlsx")
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        for name, df in data_dict.items():
            # L'export Excel de Pandas place chaque donnée dans une case séparée
            df.to_excel(writer, sheet_name=name)
    
    print(f"\n✅ Nettoyage terminé et centralisé dans : {excel_path}")
    print(f"📊 Univers final : {len(df_static)} entreprises.")

if __name__ == "__main__":
    main()