# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 16:45:42 2026

@author: alfon
"""

# imput_and_regen_linear.py
import pandas as pd
from pathlib import Path

# Ajusta rutas si hace falta
OUT_FULL = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_full_with_transforms.csv")
OUT_LINEAR = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_for_linear.csv")
SCALER_PARAMS_OUT = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/scaler_params_manual.csv")
BACKUP_LINEAR = OUT_LINEAR.with_suffix('.backup.csv')

# Cargar full
df = pd.read_csv(OUT_FULL, encoding='utf-8-sig', low_memory=False)

# 1) Imputar runtimeMinutes con la mediana (si existe y tiene NaNs)
if 'runtimeMinutes' in df.columns:
    med_runtime = df['runtimeMinutes'].median(skipna=True)
    n_na = df['runtimeMinutes'].isna().sum()
    print(f"runtimeMinutes NaNs before: {n_na}, median: {med_runtime}")
    if n_na > 0:
        df['runtimeMinutes'] = df['runtimeMinutes'].fillna(med_runtime)
        print("Imputación hecha (mediana).")
else:
    print("No existe columna 'runtimeMinutes' en full — nada que imputar.")

# 2) Definir features lineales como en el pipeline original
linear_feats = ['log10_numVotes','log10_popularity','log10_votes_per_year',
                'n_directors','n_writers','n_actors_listed','runtimeMinutes','edad_pelicula','is_long']
linear_feats = [c for c in linear_feats if c in df.columns]

# 3) Preparar matriz X_lin (llenar NaNs con 0)
X_lin = df[linear_feats].fillna(0).astype(float)

# 4) Escalado robusto manual: mediana / IQR
medians = X_lin.median(axis=0)
q75 = X_lin.quantile(0.75)
q25 = X_lin.quantile(0.25)
iqr = (q75 - q25).replace(0, 1.0)

X_lin_scaled_vals = (X_lin - medians) / iqr
scaled_col_names = [c + '_scaled' for c in linear_feats]
X_lin_scaled = pd.DataFrame(X_lin_scaled_vals.values, columns=scaled_col_names, index=df.index)

# 5) Guardar parámetros de escalado
scaler_params = pd.DataFrame({
    'feature': linear_feats,
    'median': medians.values,
    'q25': q25.values,
    'q75': q75.values,
    'iqr': iqr.values
})
scaler_params.to_csv(SCALER_PARAMS_OUT, index=False, encoding='utf-8-sig')
print("scaler_params saved to:", SCALER_PARAMS_OUT)

# 6) Construir df_linear (identificadores + escaladas + genres/langs)
id_cols = [c for c in ['tconst','title','averageRating'] if c in df.columns]
extra = [c for c in df.columns if c.startswith('genre_') or c.startswith('lang_')]
df_linear_new = pd.concat([df[id_cols].reset_index(drop=True), X_lin_scaled.reset_index(drop=True), df[extra].reset_index(drop=True)], axis=1)

# 7) Backup de OUT_LINEAR si existe y escribir nuevo CSV (sobrescribe)
if OUT_LINEAR.exists():
    OUT_LINEAR.replace(BACKUP_LINEAR)
    print("Backup del antiguo dataset_for_linear.csv guardado en:", BACKUP_LINEAR)
df_linear_new.to_csv(OUT_LINEAR, index=False, encoding='utf-8-sig')
print("Nuevo dataset_for_linear.csv guardado en:", OUT_LINEAR)

# 8) Comprobación rápida: no NaNs en columnas escaladas
scaled_nans = df_linear_new[scaled_col_names].isna().sum().sum()
print("NaNs totales en columnas escaladas (debe ser 0):", int(scaled_nans))