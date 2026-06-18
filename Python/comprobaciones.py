# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 16:35:43 2026

@author: alfon
"""

import pandas as pd
from pathlib import Path

# Ajusta rutas si hace falta
OUT_TREES = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_for_trees.csv")
OUT_LINEAR = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_for_linear.csv")
OUT_FULL = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_full_with_transforms.csv")
SCALER_PARAMS = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/scaler_params_manual.csv")

# Cargar
df_trees = pd.read_csv(OUT_TREES, encoding='utf-8-sig', low_memory=False)
df_linear = pd.read_csv(OUT_LINEAR, encoding='utf-8-sig', low_memory=False)
df_full = pd.read_csv(OUT_FULL, encoding='utf-8-sig', low_memory=False)
scaler_params = pd.read_csv(SCALER_PARAMS, encoding='utf-8-sig') if SCALER_PARAMS.exists() else None

print("Shapes:")
print(" full:", df_full.shape)
print(" trees:", df_trees.shape)
print(" linear:", df_linear.shape)
print()

# 1) Filas concordantes
print("Concordancia filas:")
print(" full vs trees equal rows:", df_full.shape[0] == df_trees.shape[0])
print(" full vs linear equal rows:", df_full.shape[0] == df_linear.shape[0])
print()

# 2) Duplicados por tconst (si existe)
if 'tconst' in df_full.columns:
    for name, df in [('full', df_full), ('trees', df_trees), ('linear', df_linear)]:
        dup = df.duplicated(subset=['tconst']).sum()
        print(f"Duplicados en {name} por tconst: {dup}")
    print()

# 3) Nulls por fichero (top columnas con más nulos)
def top_nulls(df, n=10):
    s = df.isna().sum().sort_values(ascending=False)
    return s[s>0].head(n)
print("Top nulls en full:")
print(top_nulls(df_full, 20))
print("Top nulls en trees:")
print(top_nulls(df_trees, 20))
print("Top nulls en linear:")
print(top_nulls(df_linear, 20))
print()

# 4) Estadísticos clave
for col in ['numVotes','votes_per_year','averageRating','log10_numVotes','log10_votes_per_year']:
    if col in df_full.columns:
        print(col, df_full[col].describe(percentiles=[0.01,0.05,0.5,0.95,0.99]).to_string())
        print()

# 5) Comprobar one-hot idiomas
lang_cols = [c for c in df_full.columns if c.startswith('lang_')]
print("Lang columns count:", len(lang_cols), lang_cols[:20])
if lang_cols:
    # sum por fila (debería ser 1 si exactly one-hot con lang_other, o >=1 si multiple flags)
    s = df_full[lang_cols].sum(axis=1)
    counts = s.value_counts().sort_index()
    print("Distribución de suma de lang_* por fila (value:count):")
    print(counts.to_string())
    # porcentaje filas con suma==1
    pct_one = (s==1).mean() * 100
    print(f"% filas con suma==1: {pct_one:.2f}%")
print()

# 6) Comprobar que df_linear tiene columnas escaladas y que aparecen en scaler_params
scaled_cols = [c for c in df_linear.columns if c.endswith('_scaled')]
print("Scaled cols en linear:", len(scaled_cols), scaled_cols[:30])
if scaler_params is not None:
    missing = [c for c in scaler_params['feature'].tolist() if c + '_scaled' not in df_linear.columns]
    print("Features en scaler_params no presentes escaladas en linear:", missing)
print()

# 7) Ranges y consistencia p95/p99
if 'numVotes_p99' in df_full.columns and 'numVotes' in df_full.columns:
    bad = (df_full['numVotes_p99'] > df_full['numVotes']).sum()
    print("Filas donde numVotes_p99 > numVotes (debe ser 0):", bad)
if 'numVotes_p95' in df_full.columns and 'numVotes' in df_full.columns:
    bad2 = (df_full['numVotes_p95'] > df_full['numVotes']).sum()
    print("Filas donde numVotes_p95 > numVotes (debe ser 0):", bad2)
print()

# 8) Distribución de bins y ranks (no todo en una sola categoría)
for b in [c for c in df_full.columns if c.endswith('_qbin')][:10]:
    vc = df_full[b].value_counts(normalize=True, dropna=False).sort_index()
    print("qbin:", b, " distribución (top):")
    print(vc.head(10).to_string())
    print()

for r in [c for c in df_full.columns if c.startswith('rank_')][:10]:
    # verificar percentiles tienen rango 0..1
    rmin, rmax = df_full[r].min(), df_full[r].max()
    print(r, "min,max:", rmin, rmax)
print()

# 9) Filas con muchas columnas nulas
row_null_counts = df_full.isna().sum(axis=1)
many_null_rows = (row_null_counts > (df_full.shape[1] * 0.5)).sum()
print("Filas con >50% columnas nulas en full:", many_null_rows)
print()

# 10) Revisar tipos de columnas importantes
for c in ['startYear','runtimeMinutes','n_directors','n_writers','n_actors_listed','is_long','is_adult']:
    if c in df_full.columns:
        print(c, "dtype:", df_full[c].dtype, "NaNs:", df_full[c].isna().sum())
print()

# 11) Opcional: ver primeras filas problemáticas si algo falla
# Ejemplo: si hay filas con suma lang_* != 1, mostrar primeras 5
if lang_cols:
    bad_lang_idx = df_full[df_full[lang_cols].sum(axis=1) != 1].head(5)
    if not bad_lang_idx.empty:
        print("Ejemplo filas con suma lang_* != 1 (primeras 5):")
        print(bad_lang_idx[['tconst'] + lang_cols].head(5).to_string(index=False))