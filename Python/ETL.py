# -*- coding: utf-8 -*-
"""
Created on Wed Mar 11 19:49:28 2026

@author: alfon
"""

# reduce_imdb_to_csv.py
# Requisitos: pandas
# Uso: python reduce_imdb_to_csv.py

import pandas as pd

# Rutas de entrada (modifica si tus ficheros están gz o sin comprimir)
PATH_BASICS = "C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/title.basics.tsv"
PATH_RATINGS = "C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/title.ratings.tsv"
PATH_CREW = "C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/title.crew.tsv"
PATH_PRINC = "C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/title.principals.tsv"

# Rutas de salida
OUT_BASICS = "basics_movies.csv"
OUT_RATINGS = "ratings_movies.csv"
OUT_CREW = "crew_movies.csv"
OUT_PRINC = "principals_movies.csv"

CHUNKSIZE = 200_000
na_vals = ["\\N"]

# 1) Extraer tconst de basics: sólo movies y no adult
print("Step 1: filter basics -> extracting movie tconst set")
movie_ids = set()
usecols_basics = ["tconst","titleType","primaryTitle","originalTitle","isAdult","startYear","runtimeMinutes","genres"]
for chunk in pd.read_csv(PATH_BASICS, sep="\t", usecols=usecols_basics, chunksize=CHUNKSIZE, na_values=na_vals, dtype=str):
    c = chunk[(chunk["titleType"] == "movie") & (chunk["isAdult"].isin([None, "0", "0.0"]) | chunk["isAdult"].isna())]
    movie_ids.update(c["tconst"].dropna().unique())
print(f"Found {len(movie_ids)} movie tconsts in basics")

# 2) Limitar a títulos con rating
print("Step 2: intersect with ratings tconsts (keeps only movies that appear in ratings)")
rating_ids = set()
for chunk in pd.read_csv(PATH_RATINGS, sep="\t", usecols=["tconst"], chunksize=CHUNKSIZE, na_values=na_vals, dtype=str):
    rating_ids.update(chunk["tconst"].dropna().unique())
common_ids = movie_ids.intersection(rating_ids)
print(f"After intersect with ratings: {len(common_ids)} movies retained")

# Use common_ids as the canonical set
canon_ids = common_ids

# Helper to stream-filter and write CSV (append mode)
def stream_filter_write(in_path, usecols, out_path, filter_col="tconst", transform_fn=None):
    first = True
    for chunk in pd.read_csv(in_path, sep="\t", usecols=usecols, chunksize=CHUNKSIZE, na_values=na_vals, dtype=str):
        filt = chunk[chunk[filter_col].isin(canon_ids)]
        if filt.empty:
            continue
        if transform_fn:
            filt = transform_fn(filt)
        filt.to_csv(out_path, mode="a", index=False, header=first)
        first = False

# 3) Create reduced basics CSV (keep useful columns)
print("Step 3: write reduced basics CSV")
usecols = ["tconst","primaryTitle","originalTitle","isAdult","startYear","runtimeMinutes","genres"]
def basics_transform(df):
    df["startYear"] = pd.to_numeric(df["startYear"], errors="coerce").astype("Int64")
    df["runtimeMinutes"] = pd.to_numeric(df["runtimeMinutes"], errors="coerce").astype("Float32")
    return df[usecols]
# remove output if exists
import os
for f in (OUT_BASICS, OUT_RATINGS, OUT_CREW, OUT_PRINC):
    try: os.remove(f)
    except: pass

stream_filter_write(PATH_BASICS, usecols, OUT_BASICS, transform_fn=basics_transform)

# 4) Reduced ratings CSV
print("Step 4: write reduced ratings CSV")
stream_filter_write(PATH_RATINGS, ["tconst","averageRating","numVotes"], OUT_RATINGS,
                    transform_fn=lambda df: df.assign(averageRating=pd.to_numeric(df["averageRating"], errors="coerce").astype("Float32"),
                                                      numVotes=pd.to_numeric(df["numVotes"], errors="coerce").astype("Int32"))[["tconst","averageRating","numVotes"]])

# 5) Reduced crew CSV (keep tconst, directors, writers)
print("Step 5: write reduced crew CSV")
stream_filter_write(PATH_CREW, ["tconst","directors","writers"], OUT_CREW)

# 6) Reduced principals CSV (keep tconst, ordering, nconst, category, job, characters)
print("Step 6: write reduced principals CSV")
stream_filter_write(PATH_PRINC, ["tconst","ordering","nconst","category","job","characters"], OUT_PRINC)

print("Finished. Output files:")
print(OUT_BASICS)
print(OUT_RATINGS)
print(OUT_CREW)
print(OUT_PRINC)
