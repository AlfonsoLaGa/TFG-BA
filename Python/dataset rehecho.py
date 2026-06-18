# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 18:17:54 2026

@author: alfon
"""

# recon_dataset_memory_efficient_no_tqdm.py
import pandas as pd
import numpy as np
import json
from pathlib import Path
from collections import Counter
import re

# ---------- AJUSTA ESTAS RUTAS ----------
PATH_TITLE_BASICS    = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/title.basics.tsv")
PATH_TITLE_RATINGS   = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/title.ratings.tsv")
PATH_TITLE_CREW      = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/title.crew.tsv")
PATH_TITLE_PRINCIPALS= Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/title.principals.tsv")
TMDB_JSON_DIR        = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/tmdb_out")  # contiene tmdb_summary_{tconst}.json
OUT_CSV              = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_final")
CURRENT_YEAR = 2025
MIN_VOTES = 5000
MIN_YEAR = 2000
CHUNKSIZE = 200_000
# ----------------------------------------

def read_tsv_cols(path, usecols):
    return pd.read_csv(path, sep='\t', dtype=str, na_values=['\\N'], usecols=usecols, chunksize=CHUNKSIZE, low_memory=True)

# 1) Filtrar ratings por numVotes >= MIN_VOTES (chunks)
print("Filtrando ratings por numVotes >=", MIN_VOTES)
usecols_ratings = ['tconst','averageRating','numVotes']
ratings_keep = []
for chunk in read_tsv_cols(PATH_TITLE_RATINGS, usecols_ratings):
    chunk['numVotes'] = pd.to_numeric(chunk['numVotes'], errors='coerce').fillna(0)
    chunk['averageRating'] = pd.to_numeric(chunk['averageRating'], errors='coerce')
    filtered = chunk[chunk['numVotes'] >= MIN_VOTES]
    if not filtered.empty:
        ratings_keep.append(filtered)
if not ratings_keep:
    raise SystemExit("No hay títulos con >= MIN_VOTES")
ratings_df = pd.concat(ratings_keep, ignore_index=True)
print("Titulos con >=", MIN_VOTES, ":", len(ratings_df))

# 2) Filtrar basics por year >= MIN_YEAR y titleType == 'movie' (chunks), y limitar a tconst de ratings_df
tconsts_votes = set(ratings_df['tconst'].unique())
print("Filtrando basics por year >=", MIN_YEAR, "y titleType == movie")
basics_cols = ['tconst','titleType','primaryTitle','originalTitle','isAdult','startYear','runtimeMinutes','genres']
basics_keep = []
for chunk in read_tsv_cols(PATH_TITLE_BASICS, basics_cols):
    chunk['startYear'] = pd.to_numeric(chunk['startYear'], errors='coerce')
    mask = chunk['tconst'].isin(tconsts_votes) & (chunk['titleType'] == 'movie') & (chunk['startYear'] >= MIN_YEAR)
    filtered = chunk.loc[mask].copy()
    if not filtered.empty:
        basics_keep.append(filtered)
if not basics_keep:
    raise SystemExit("No hay títulos que cumplan votos y año")
basics_df = pd.concat(basics_keep, ignore_index=True)
print("Titulos tras filtro votos+año:", len(basics_df))

# 3) Reducir ratings_df a los tconst que sobreviven
survivors = set(basics_df['tconst'].unique())
ratings_df = ratings_df[ratings_df['tconst'].isin(survivors)].reset_index(drop=True)
print("Ratings reducido a survivors:", len(ratings_df))

# 4) Leer crew por chunks solo para survivors y computar n_directors/n_writers
crew_cols = ['tconst','directors','writers']
n_directors = {}
n_writers = {}
print("Procesando crew para survivors...")
for chunk in read_tsv_cols(PATH_TITLE_CREW, crew_cols):
    chunk = chunk[chunk['tconst'].isin(survivors)]
    if chunk.empty: continue
    for _, r in chunk.iterrows():
        t = r['tconst']
        d = r.get('directors')
        w = r.get('writers')
        n_directors[t] = 0 if pd.isna(d) else len([x for x in str(d).split(',') if x.strip()])
        n_writers[t] = 0 if pd.isna(w) else len([x for x in str(w).split(',') if x.strip()])

# 5) Leer principals por chunks y contar actores/actrices listados
actors_counts = {}
print("Procesando principals para contar actores...")
for chunk in read_tsv_cols(PATH_TITLE_PRINCIPALS, ['tconst','category']):
    chunk = chunk[chunk['tconst'].isin(survivors)]
    if chunk.empty: continue
    chunk['is_actor'] = chunk['category'].isin(['actor','actress'])
    grp = chunk.groupby('tconst')['is_actor'].sum()
    for t, cnt in grp.items():
        actors_counts[t] = actors_counts.get(t, 0) + int(cnt)

# 6) Montar DataFrame base uniendo basics + ratings + contadores
basics_df['title'] = basics_df['primaryTitle'].fillna(basics_df['originalTitle'])
base = basics_df[['tconst','title','isAdult','startYear','runtimeMinutes','genres']].set_index('tconst')
ratings_df = ratings_df.set_index('tconst')
df = base.join(ratings_df[['averageRating','numVotes']], how='left').reset_index()

# 7) Añadir contadores (llenar 0 si faltan)
df['n_directors'] = df['tconst'].map(n_directors).fillna(0).astype(int)
df['n_writers'] = df['tconst'].map(n_writers).fillna(0).astype(int)
df['n_actors_listed'] = df['tconst'].map(actors_counts).fillna(0).astype(int)

# 8) Tipos y edad
df['startYear'] = pd.to_numeric(df['startYear'], errors='coerce')
df['runtimeMinutes'] = pd.to_numeric(df['runtimeMinutes'], errors='coerce')
df['is_adult'] = pd.to_numeric(df['isAdult'], errors='coerce').fillna(0).astype(int)
df['edad_pelicula'] = (CURRENT_YEAR - df['startYear']).where(df['startYear'].le(CURRENT_YEAR), np.nan)
df['edad_eff'] = df['edad_pelicula'].fillna(df['edad_pelicula'].median() if df['edad_pelicula'].notna().any() else 5).clip(lower=2)

# 9) Leer JSON TMDB solo para survivors, con prints periódicos
df = df.set_index('tconst')
df['popularity'] = 0.0
df['original_language'] = 'unk'
total = len(df)
print("Leyendo JSONs TMDB para", total, "títulos (prints cada 500)")
for i, t in enumerate(df.index.tolist(), 1):
    p = TMDB_JSON_DIR / f"tmdb_summary_{t}.json"
    if p.exists():
        try:
            with open(p, encoding='utf-8') as f:
                pdata = json.load(f)
            pop = pdata.get('popularity')
            lang = pdata.get('original_language') or pdata.get('originalLanguage') or None
            if isinstance(pop, (int, float)):
                df.at[t, 'popularity'] = float(pop)
            if lang:
                df.at[t, 'original_language'] = str(lang)
        except Exception:
            pass
    if i % 500 == 0 or i == total:
        print(f"Procesados {i}/{total} JSONs")
df = df.reset_index()

# 10) Generos top-20 en este subconjunto
df['genres'] = df['genres'].fillna('')
df['genres_list'] = df['genres'].apply(lambda x: [] if not x else str(x).split(','))
all_genres = Counter(g for lst in df['genres_list'] for g in lst if g)
top_genres = [g for g,_ in all_genres.most_common(20)]
for g in top_genres:
    df['genre_'+re.sub(r'\W+','_',g.lower())] = df['genres_list'].apply(lambda lst: int(g in lst))

# 11) Outliers: clip p99 + log1p para numVotes y popularity
def clip_p99_and_log1p_col(s):
    s = pd.to_numeric(s, errors='coerce').fillna(0)
    p99 = s.quantile(0.99)
    s_p99 = s.clip(upper=p99)
    return s_p99, np.log1p(s_p99), p99

df['numVotes'] = pd.to_numeric(df['numVotes'], errors='coerce').fillna(0)
df['numVotes_p99'], df['log1p_numVotes_p99'], p99_votes = clip_p99_and_log1p_col(df['numVotes'])
df['popularity'] = pd.to_numeric(df['popularity'], errors='coerce').fillna(0)
df['popularity_p99'], df['log1p_popularity_p99'], p99_pop = clip_p99_and_log1p_col(df['popularity'])

# 12) Ratios y is_long
df['votes_per_year_p99'] = df['numVotes_p99'] / df['edad_eff']
df['log1p_votes_per_year_p99'] = np.log1p(df['votes_per_year_p99'].clip(lower=0))
df['is_long'] = (df['runtimeMinutes'] > 120).astype(int).fillna(0).astype(int)

# 13) Seleccionar columnas finales
final_cols = [
    'tconst','title','startYear','runtimeMinutes','averageRating','numVotes','popularity',
    'edad_pelicula','n_directors','n_writers','n_actors_listed','is_adult','is_long',
    'numVotes_p99','log1p_numVotes_p99','popularity_p99','log1p_popularity_p99',
    'votes_per_year_p99','log1p_votes_per_year_p99'
]
final_cols += [c for c in df.columns if c.startswith('genre_')]
final_cols += ['original_language']
final_cols = [c for c in final_cols if c in df.columns]

out = df[final_cols].copy()

# 14) Filtrado final (ya aplicado) y eliminar sin averageRating
out = out.dropna(subset=['averageRating']).reset_index(drop=True)

# 15) Guardar CSV final
print("Filas finales:", len(out))
print("Guardando CSV en:", OUT_CSV)
out.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
print("Guardado OK")