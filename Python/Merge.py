# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 18:51:22 2026

@author: alfon
"""
# feature_engineering_debug_fast.py
# Requisitos: pandas, numpy
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# --- Config ---
DATA_DIR = Path(r"C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG")  
BASICS = DATA_DIR / "C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/basics_movies.csv"
RATINGS = DATA_DIR / "C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/ratings_movies.csv"
CREW = DATA_DIR / "C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/crew_movies.csv"
PRINC_REDUCED = DATA_DIR / "C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/principals_reduced_top3.csv"
OUT = DATA_DIR / "dataset_features.csv"

DEBUG = False  # True -> leer pocas filas para debug rápido
CHUNKSIZE = 100_000

def read_csv_with_progress(path, **kwargs):
    print(f"-> Leyendo {path.name} ...")
    if DEBUG:
        df = pd.read_csv(path, nrows=2000, **kwargs)
        print(f"   (DEBUG) leído {len(df)} filas")
        return df
    try:
        df = pd.read_csv(path, low_memory=False, **kwargs)
        print(f"   leído {len(df)} filas")
        return df
    except Exception as e:
        print("   lectura directa falló, intentando por chunks:", e)
        chunks = []
        for chunk in pd.read_csv(path, chunksize=CHUNKSIZE, **kwargs):
            chunks.append(chunk)
            print(f"   chunk leído, acumulado {sum(len(c) for c in chunks)} filas")
        df = pd.concat(chunks, ignore_index=True)
        print(f"   concatenado total {len(df)} filas")
        return df

def explode_persons(df_src, col, sep=","):
    s = df_src[["tconst", col]].dropna()
    s = s[s[col] != ""]
    s = s.assign(**{col: s[col].str.split(sep)})
    s = s.explode(col)
    s[col] = s[col].str.strip()
    return s[["tconst", col]].rename(columns={col: "nconst"})

def main():
    print("Inicio pipeline de features (versión rápida)")
    basics = read_csv_with_progress(BASICS, dtype=str)
    ratings = read_csv_with_progress(RATINGS, dtype={"tconst":str})
    crew = read_csv_with_progress(CREW, dtype=str)
    principals = read_csv_with_progress(PRINC_REDUCED, dtype=str)

    print("-> Convertir tipos y crear target")
    basics["startYear"] = pd.to_numeric(basics.get("startYear"), errors="coerce")
    basics["runtimeMinutes"] = pd.to_numeric(basics.get("runtimeMinutes"), errors="coerce")
    ratings["numVotes"] = pd.to_numeric(ratings.get("numVotes"), errors="coerce").fillna(0).astype(int)
    ratings["averageRating"] = pd.to_numeric(ratings.get("averageRating"), errors="coerce")
    ratings["log_numVotes"] = np.log1p(ratings["numVotes"])

    print("-> Merge basics + ratings + crew + principals")
    df = basics.merge(ratings[["tconst","numVotes","averageRating","log_numVotes"]], on="tconst", how="left")
    print("   merged basics+ratings:", len(df), "filas")
    df = df.merge(crew, on="tconst", how="left")
    print("   merged crew:", len(df), "filas")
    df = df.merge(principals, on="tconst", how="left")
    print("   merged principals:", len(df), "filas")

    print("-> Procesar genres y conteos")
    def split_genres(s):
        if pd.isna(s) or s in ["\\N",""]:
            return []
        return [g.strip() for g in s.replace(",", "|").split("|") if g.strip()]
    df["genres_list"] = df["genres"].apply(split_genres)
    all_genres = pd.Series([g for sub in df["genres_list"].dropna() for g in sub]).value_counts().head(50).index.tolist()
    for g in all_genres:
        df[f"genre_{g}"] = df["genres_list"].apply(lambda L: int(g in L))

    df["is_adult"] = df.get("isAdult").astype(str).map({"0":0,"1":1}).fillna(0).astype(int)
    df["n_actors_listed"] = pd.to_numeric(df.get("n_actors_listed"), errors="coerce").fillna(0).astype(int)
    df["n_directors"] = df.get("directors", "").fillna("").apply(lambda s: 0 if s=="" else len([x for x in s.split(",") if x.strip()]))
    df["n_writers"] = df.get("writers", "").fillna("").apply(lambda s: 0 if s=="" else len([x for x in s.split(",") if x.strip()]))

    print("-> Crear agregados por persona (vectorizado)")
    # Explode directors and actors to (tconst, nconst)
    directors_exp = explode_persons(crew, "directors", sep=",")
    actor_cols = [c for c in ["top_actor_1","top_actor_2","top_actor_3"] if c in principals.columns]
    if actor_cols:
        actors_long = principals[["tconst"] + actor_cols].melt(id_vars="tconst", value_name="nconst").dropna()
        actors_long = actors_long[actors_long["nconst"] != ""][["tconst","nconst"]]
    else:
        actors_long = pd.DataFrame(columns=["tconst","nconst"])

    # Combine person-title pairs
    person_titles = pd.concat([directors_exp, actors_long], ignore_index=True).drop_duplicates()
    print("   pares persona-titulo:", len(person_titles))

    # Join with ratings to compute person stats
    person_titles = person_titles.merge(ratings[["tconst","numVotes","averageRating"]], on="tconst", how="left")
    person_stats = person_titles.groupby("nconst").agg(
        person_avg_numVotes = ("numVotes", lambda s: np.nanmean(s) if len(s)>0 else np.nan),
        person_avg_rating = ("averageRating", lambda s: np.nanmean(s) if len(s)>0 else np.nan),
        person_n_titles = ("tconst", "nunique")
    ).reset_index()
    # fill NaN avg numVotes with 0 for popularity metric (optional)
    person_stats["person_avg_numVotes"] = person_stats["person_avg_numVotes"].fillna(0)
    print("   personas agregadas:", len(person_stats))

    # Map-based/vectorized aggregation for directors
    if not directors_exp.empty:
        directors_with_stats = directors_exp.merge(person_stats[["nconst","person_avg_numVotes"]], on="nconst", how="left")
        director_pop = directors_with_stats.groupby("tconst", as_index=False)["person_avg_numVotes"].mean().rename(columns={"person_avg_numVotes":"director_pop_avgVotes"})
        df = df.merge(director_pop, on="tconst", how="left")
    else:
        df["director_pop_avgVotes"] = np.nan

    # Vectorized aggregation for top-3 actors
    if not actors_long.empty:
        actors_with_stats = actors_long.merge(person_stats[["nconst","person_avg_numVotes"]], on="nconst", how="left")
        actors_pop = actors_with_stats.groupby("tconst", as_index=False)["person_avg_numVotes"].mean().rename(columns={"person_avg_numVotes":"actors_top3_pop_avgVotes"})
        df = df.merge(actors_pop, on="tconst", how="left")
    else:
        df["actors_top3_pop_avgVotes"] = np.nan

    print("-> Imputaciones y transformaciones finales")
    num_cols = ["runtimeMinutes","n_directors","n_writers","n_actors_listed","director_pop_avgVotes","actors_top3_pop_avgVotes","averageRating"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c+"_imputed"] = df[c].fillna(df[c].median())

    df["log_runtime"] = np.log1p(df["runtimeMinutes"].fillna(0))
    df["log_nactors"] = np.log1p(df["n_actors_listed"].fillna(0))
    df["target_numVotes"] = df["numVotes"].fillna(0)
    df["target_log_numVotes"] = df.get("log_numVotes")

    keep = [
        "tconst","titleType","startYear","log_runtime","is_adult",
        "n_directors","n_writers","n_actors_listed","log_nactors",
        "director_pop_avgVotes","actors_top3_pop_avgVotes","averageRating",
        "target_numVotes","target_log_numVotes"
    ]
    keep += [c for c in df.columns if c.startswith("genre_")]
    keep = [c for c in keep if c in df.columns]

    dataset = df[keep].copy()
    dataset.to_csv(OUT, index=False)
    print("Dataset guardado en:", OUT)
    print("Fin.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrumpido por usuario", file=sys.stderr)
        raise


