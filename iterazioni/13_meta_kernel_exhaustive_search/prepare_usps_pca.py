"""Prepara il dataset USPS per il blocco 'meta' (kernel di grado alto):
- filtra le sole cifre 4 e 9 (la coppia piu' confusa in letteratura nel
  riconoscimento di cifre scritte a mano - tratti simili, asta verticale
  + anello in alto), 852 + 821 = 1673 righe;
- riduce le 256 feature pixel (gia' normalizzate 0-1) a 55 componenti
  principali (PCA fit SOLO sul sottoinsieme 4vs9, non sull'intero
  dataset a 10 classi - piu' rilevante per distinguere proprio queste
  due cifre) - 55 componenti = 90% della varianza spiegata su questo
  sottoinsieme (verificato a valle, stampato in output).

Uso: python3 prepare_usps_pca.py
Input: usps.csv (256 feature f1..f256 + label 0-9, gia' preparato da
       train+test uniti dell'usps.h5 originale).
Output: usps_pca55_4vs9.csv (55 feature pc1..pc55 + label 4/9) - pronto
        per la pipeline standard del progetto (load_dataset binarizza
        automaticamente 2 valori distinti di label)."""

import pandas as pd
from sklearn.decomposition import PCA

N_COMPONENTS = 55
DIGITS = (4, 9)

df = pd.read_csv("usps.csv")
subset = df[df["label"].isin(DIGITS)].reset_index(drop=True)
print(f"righe selezionate ({DIGITS[0]} vs {DIGITS[1]}): {len(subset)}")
print(subset["label"].value_counts().to_dict())

X = subset.drop(columns=["label"]).to_numpy()
labels = subset["label"].to_numpy()

pca = PCA(n_components=N_COMPONENTS)
X_reduced = pca.fit_transform(X)
explained = pca.explained_variance_ratio_.sum()
print(
    f"{N_COMPONENTS} componenti -> {explained * 100:.2f}% varianza spiegata (sul sottoinsieme {DIGITS[0]} vs {DIGITS[1]})"
)

columns = [f"pc{i + 1}" for i in range(N_COMPONENTS)]
out = pd.DataFrame(X_reduced, columns=columns)
out["label"] = labels

out_path = "usps_pca55_4vs9.csv"
out.to_csv(out_path, index=False)
print(f"scritto {out_path}: {out.shape[0]} righe, {out.shape[1] - 1} feature + label")
