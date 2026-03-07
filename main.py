from lib.data_util import clean_all

def main():
    print("🚀 Début nettoyage des données Partie 1")
    df_static, df_CO2, df_rev, df_prices = clean_all()
    print("✅ Nettoyage terminé, fichiers sauvegardés dans Data_2026/cleaned/")
    
    # Vérification rapide
    print("\nExemple de Static_clean.csv :")
    print(df_static.head())
    print("\nExemple de CO2_clean.csv :")
    print(df_CO2.iloc[:5, :5])
    print("\nExemple de Revenue_clean.csv :")
    print(df_rev.iloc[:5, :5])
    print("\nExemple de Prices_clean.csv :")
    print(df_prices.iloc[:5, :5])

if __name__ == "__main__":
    main()