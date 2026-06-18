# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 16:17:10 2026

@author: alfon
"""

# finalize_transformations_full_no_sklearn.py
import pandas as pd
import numpy as np
from pathlib import Path

# ---------- AJUSTA RUTAS Y PARÁMETROS ----------
PATH_IN = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_final.csv")   # ajusta
OUT_TREES = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_for_trees.csv")
OUT_LINEAR = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_for_linear.csv")
OUT_FULL = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_full_with_transforms.csv")
SCALER_PARAMS_OUT = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/scaler_params_manual.csv")
CURRENT_YEAR = 2025
AGE_FLOOR = 5   # floor para edad efectiva
N_BINS = 5
TOP_LANGS = 10  # top-N idiomas para one-hot
# -------------------------------------------------

df = pd.read_csv(PATH_IN, encoding='utf-8-sig', low_memory=False)

# 1) Asegurar numéricos
num_cols = ['numVotes','popularity','averageRating','startYear','runtimeMinutes',
            'numVotes_p99','popularity_p99','votes_per_year_p99']
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

# 2) edad_pelicula y edad_eff (recalcular si hace falta)
df['startYear'] = pd.to_numeric(df.get('startYear'), errors='coerce')
df['edad_pelicula'] = (CURRENT_YEAR - df['startYear']).where(df['startYear'].le(CURRENT_YEAR), np.nan)
median_age = df['edad_pelicula'].median(skipna=True) if df['edad_pelicula'].notna().any() else AGE_FLOOR
df['edad_eff'] = df['edad_pelicula'].fillna(median_age).clip(lower=AGE_FLOOR)

# 3) Recalcular votes_per_year (usar numVotes crudo)
df['numVotes'] = pd.to_numeric(df.get('numVotes'), errors='coerce').fillna(0)
df['votes_per_year'] = df['numVotes'] / df['edad_eff']
df['votes_per_year'] = df['votes_per_year'].fillna(0)

# 4) Funciones auxiliares: clip p95, log10, rank, bins
def make_transforms(df, col, n_bins=N_BINS):
    out = {}
    p95 = df[col].quantile(0.95)
    out[f'{col}_p95'] = df[col].clip(upper=p95)
    out[f'log10_{col}'] = np.log10(out[f'{col}_p95'] + 1)
    out[f'rank_{col}'] = df[col].rank(pct=True)
    try:
        out[f'{col}_qbin'] = pd.qcut(df[col].rank(method='first'), q=n_bins, labels=False, duplicates='drop')
    except Exception:
        out[f'{col}_qbin'] = pd.cut(df[col], bins=n_bins, labels=False, duplicates='drop')
    return out

to_transform = ['numVotes','popularity','votes_per_year']
for c in to_transform:
    transforms = make_transforms(df, c)
    for k,v in transforms.items():
        df[k] = v

# 5) Asegurar numVotes_p99 si no existe
df['numVotes_p99'] = pd.to_numeric(df.get('numVotes_p99'), errors='coerce')
if 'numVotes' in df.columns and (df['numVotes_p99'].isna().all()):
    df['numVotes_p99'] = df['numVotes'].clip(upper=df['numVotes'].quantile(0.99))

# 6) One-hot top-N idiomas + lang_other
if 'original_language' in df.columns:
    df['original_language'] = df['original_language'].fillna('unk').astype(str)
    top_langs = df['original_language'].value_counts().nlargest(TOP_LANGS).index.tolist()
    for lang in top_langs:
        col = 'lang_' + lang.lower().replace('-', '_').replace(' ', '_')
        df[col] = (df['original_language'] == lang).astype(int)
    df['lang_other'] = (~df['original_language'].isin(top_langs)).astype(int)
else:
    df['original_language'] = 'unk'
    df['lang_other'] = 1

# 7) Preparar dataset para árboles (sin scaling)
feat_common = [
    'tconst','title','startYear','runtimeMinutes','averageRating','numVotes','popularity',
    'edad_pelicula','edad_eff','n_directors','n_writers','n_actors_listed','is_adult','is_long'
]
tree_add = []
for c in to_transform:
    tree_add += [f'{c}_p95', f'rank_{c}', f'{c}_qbin']
tree_feats = feat_common + tree_add + [c for c in df.columns if c.startswith('genre_')] + [c for c in df.columns if c.startswith('lang_')]
tree_feats = [c for c in tree_feats if c in df.columns]
df_trees = df[tree_feats].copy()

# 8) Preparar dataset para lineales/NN: usar log10_* y escalar manualmente (sin sklearn)
linear_feats = ['log10_numVotes','log10_popularity','log10_votes_per_year',
                'n_directors','n_writers','n_actors_listed','runtimeMinutes','edad_pelicula','is_long']
linear_feats = [c for c in linear_feats if c in df.columns]
X_lin = df[linear_feats].fillna(0).astype(float)

# Escalado robusto manual: (x - median) / IQR
medians = X_lin.median(axis=0)
q75 = X_lin.quantile(0.75)
q25 = X_lin.quantile(0.25)
iqr = (q75 - q25).replace(0, 1.0)  # evitar división por cero

X_lin_scaled_vals = (X_lin - medians) / iqr
scaled_col_names = [c + '_scaled' for c in linear_feats]
X_lin_scaled = pd.DataFrame(X_lin_scaled_vals.values, columns=scaled_col_names, index=df.index)

# guardar parámetros de escalado
scaler_params = pd.DataFrame({
    'feature': linear_feats,
    'median': medians.values,
    'q25': q25.values,
    'q75': q75.values,
    'iqr': iqr.values
})
scaler_params.to_csv(SCALER_PARAMS_OUT, index=False, encoding='utf-8-sig')

# unir one-hot géneros y idiomas (si presentes)
extra = [c for c in df.columns if c.startswith('genre_')] + [c for c in df.columns if c.startswith('lang_')]
extra = [c for c in extra if c in df.columns]
base_lin = df[['tconst','title','averageRating']].reset_index(drop=True) if 'tconst' in df.columns else df[['averageRating']].reset_index(drop=True)
df_linear = pd.concat([base_lin.reset_index(drop=True), X_lin_scaled.reset_index(drop=True), df[extra].reset_index(drop=True)], axis=1)

# 9) Guardar CSVs
df_trees.to_csv(OUT_TREES, index=False, encoding='utf-8-sig')
df_linear.to_csv(OUT_LINEAR, index=False, encoding='utf-8-sig')
df.to_csv(OUT_FULL, index=False, encoding='utf-8-sig')

# 10) Reporte de columnas (qué originales quedan fuera)
orig_cols = set(pd.read_csv(PATH_IN, nrows=0).columns.tolist())
all_new_cols = set(df.columns.tolist())

trees_cols = set(df_trees.columns.tolist())
linear_cols = set(df_linear.columns.tolist())

print("Guardado archivos:")
print(" - trees:", OUT_TREES, "shape:", df_trees.shape)
print(" - linear:", OUT_LINEAR, "shape:", df_linear.shape)
print(" - full:", OUT_FULL, "shape:", df.shape)
print(" - scaler params:", SCALER_PARAMS_OUT)

print("\nResumen columnas:")
print(f" - columnas originales: {len(orig_cols)}")
print(f" - columnas totales (original + nuevas): {len(all_new_cols)}")
print(f" - columnas en dataset_for_trees.csv: {len(trees_cols)}")
print(f" - columnas en dataset_for_linear.csv: {len(linear_cols)}")

out_trees = sorted(list(orig_cols - trees_cols))
out_linear = sorted(list(orig_cols - linear_cols))
new_cols = sorted(list(all_new_cols - orig_cols))

print("\nOriginales que NO están en dataset_for_trees.csv (ej. 20 primeros):")
print(out_trees[:20])
print(f"(total fuera de trees: {len(out_trees)})")

print("\nOriginales que NO están en dataset_for_linear.csv (ej. 20 primeros):")
print(out_linear[:20])
print(f"(total fuera de linear: {len(out_linear)})")

print("\nColumnas NUEVAS añadidas por las transformaciones (ej. 50 primeras):")
print(new_cols[:50])
print(f"(total nuevas: {len(new_cols)})")