"""Prepara il dataset Orange Telecom Churn per il blocco 'meta' (kernel di
grado alto): droppa le colonne categoriche (State, 51 valori; Area code, 3
valori) e quelle binarie (International plan, Voice mail plan) - un kernel
polinomiale su feature binarie non aggiunge informazione (potenza di un
binario e' il binario stesso), quindi gonfierebbero solo il pool di
candidati senza beneficio, stesso motivo per cui ttt e' escluso dal blocco
meta. Restano solo le feature numeriche continue/di conteggio + la colonna
esito (Churn).

Uso: python3 prepare_orange.py
Input: ../dataset/orange/orange.csv (merge di churn-bigml-80 + churn-bigml-20,
       3333 righe, 19 feature + Churn).
Output: orange/orange.csv (15 feature numeriche + label Churn) - pronto per
        la pipeline standard del progetto (load_dataset binarizza
        automaticamente la label)."""

import os

import pandas as pd

DROP_COLUMNS = ["State", "Area code", "International plan", "Voice mail plan"]

df = pd.read_csv("../dataset/orange/orange.csv")
print(f"righe totali: {len(df)}, colonne originali: {list(df.columns)}")

df = df.drop(columns=DROP_COLUMNS)
print(f"colonne dopo il drop: {list(df.columns)}")
print(df["Churn"].value_counts().to_dict())

os.makedirs("orange", exist_ok=True)
out_path = "orange/orange.csv"
df.to_csv(out_path, index=False)
print(f"scritto {out_path}: {df.shape[0]} righe, {df.shape[1] - 1} feature + label")
