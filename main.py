print("Ah batard tu fumes")

print("wesh samiiiii")

# Bon place au travail ! En vrai ça date j'ai pas codé ça va être la folie

# main.py
from lib.data_util import clean_all

data_folder = "data"
df_static, df_CO2, df_rev, df_prices = clean_all(data_folder)

print("Données nettoyées et sauvegardées dans data/cleaned/")