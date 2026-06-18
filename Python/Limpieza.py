# -*- coding: utf-8 -*-
"""
Created on Fri Mar 20 19:23:05 2026

@author: alfon
"""

# clean_merged_dataset.py
"""
Limpia el CSV mergeado (ruta por defecto a tu archivo).
Uso:
  python clean_merged_dataset.py
  python clean_merged_dataset.py --input "C:/ruta/al/merge.csv" --out_dir "C:/ruta/salida"
Salida:
  <out_dir>/dataset_cleaned.csv
  <out_dir>/data_quality_report.json
  <out_dir>/etl_clean.log
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_INPUT = Path(r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_features.csv")
DEFAULT_OUTDIR = DEFAULT_INPUT.parent / "etl_output"

def setup_logging(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = out_dir / "etl_clean.log"
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(fh, encoding="utf-8", mode="w"), logging.StreamHandler(sys.stdout)])
    logging.info("Logging inicializado: %s", fh)

def detect_sep_encoding(path: Path, nrows=8):
    for enc in ("utf-8", "latin-1", "cp1252"):
        for sep in (",", ";", "\t"):
            try:
                pd.read_csv(path, sep=sep, encoding=enc, nrows=nrows)
                return sep, enc
            except Exception:
                continue
    raise ValueError(f"No se pudo detectar separador/encoding para {path}")

def normalize_genres(s):
    if pd.isna(s) or str(s).strip() in ("", "\\N", "nan", "None"):
        return ""
    parts = [p.strip().lower() for p in str(s).replace("|", ",").split(",") if p.strip()]
    mapping = {"sci-fi": "science fiction", "sci fi": "science fiction", "romcom": "romance"}
    parts = [mapping.get(p, p) for p in parts]
    return ",".join(sorted(set(parts)))

def detect_outliers_percentile(series, low_q=0.001, high_q=0.999):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return pd.Series([False]*len(series), index=series.index)
    lo, hi = s.quantile(low_q), s.quantile(high_q)
    return ~series.isna() & ((pd.to_numeric(series, errors="coerce") < lo) | (pd.to_numeric(series, errors="coerce") > hi))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", help="CSV mergeado a limpiar (por defecto usa dataset_features.csv)", default=str(DEFAULT_INPUT))
    p.add_argument("--out_dir", help="Directorio de salida", default=str(DEFAULT_OUTDIR))
    args = p.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    setup_logging(out_dir)
    t0 = time.time()

    if not in_path.exists():
        logging.error("No existe el archivo de entrada: %s", in_path)
        raise SystemExit(1)

    try:
        sep, enc = detect_sep_encoding(in_path)
        logging.info("Leyendo %s (sep=%r, enc=%s)", in_path, sep, enc)
        df = pd.read_csv(in_path, sep=sep, encoding=enc, low_memory=False)
    except Exception as e:
        logging.exception("Fallo lectura input: %s", e)
        raise

    report = {"input_path": str(in_path), "input_rows": len(df), "columns_before": list(df.columns)}
    logging.info("Filas leídas: %d, columnas: %d", len(df), len(df.columns))

    # Deduplicado por tconst si existe
    if "tconst" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["tconst"], keep="first").reset_index(drop=True)
        report["dedup_tconst_removed"] = before - len(df)

    # Normalizar genres y crear lista
    if "genres" in df.columns:
        df["genres"] = df["genres"].fillna("").apply(normalize_genres)
        df["genres_list"] = df["genres"].apply(lambda s: [] if s=="" else [g.strip() for g in s.split(",") if g.strip()])

    # Conversión numérica segura
    num_cols = ["startYear","runtimeMinutes","numVotes","averageRating","n_actors_listed","n_directors","n_writers"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # isAdult a 0/1
    if "isAdult" in df.columns:
        df["is_adult"] = df["isAdult"].map({"0":0,"1":1,"0.0":0,"1.0":1}).fillna(0).astype(int)
    else:
        df["is_adult"] = 0

    # Contadores básicos (directors/writers/actors)
    if "directors" in df.columns:
        df["n_directors"] = df["directors"].fillna("").apply(lambda s: 0 if s=="" else len([x for x in str(s).split(",") if x.strip()]))
    if "writers" in df.columns:
        df["n_writers"] = df["writers"].fillna("").apply(lambda s: 0 if s=="" else len([x for x in str(s).split(",") if x.strip()]))
    if "n_actors_listed" not in df.columns:
        actor_cols = [c for c in ["top_actor_1","top_actor_2","top_actor_3"] if c in df.columns]
        if actor_cols:
            df["n_actors_listed"] = df[actor_cols].notna().sum(axis=1).astype(int)
        else:
            df["n_actors_listed"] = 0

    # Outliers y transformaciones log
    if "numVotes" in df.columns:
        df["numVotes"] = pd.to_numeric(df["numVotes"], errors="coerce").fillna(0).astype(int)
        df["log_numVotes"] = np.log1p(df["numVotes"])
        df["numVotes_outlier"] = detect_outliers_percentile(df["numVotes"])
    if "averageRating" in df.columns:
        df["averageRating"] = pd.to_numeric(df["averageRating"], errors="coerce")
        df["rating_outlier"] = detect_outliers_percentile(df["averageRating"])

    # Imputaciones por mediana para columnas numéricas relevantes
    imputed = []
    for c in ["runtimeMinutes","n_directors","n_writers","n_actors_listed","director_pop_avgVotes","actors_top3_pop_avgVotes","averageRating"]:
        if c in df.columns:
            med = float(df[c].median(skipna=True)) if df[c].notna().any() else 0.0
            df[f"{c}_imputed"] = df[c].fillna(med)
            imputed.append(c)

    # Flags de filas escasas
    required_nonnull = 3
    df["sparse_row"] = df.notna().sum(axis=1) < required_nonnull
    report["sparse_rows"] = int(df["sparse_row"].sum())

    # One-hot para géneros top (limitado)
    if "genres_list" in df.columns:
        all_genres = pd.Series([g for sub in df["genres_list"] for g in sub]).value_counts().head(30)
        for g in all_genres.index:
            df[f"genre_{g}"] = df["genres_list"].apply(lambda L: int(g in L))

    # Selección sensata de columnas de salida
    keep = ["tconst","titleType","primaryTitle","startYear","runtimeMinutes","log_numVotes",
            "is_adult","n_directors","n_writers","n_actors_listed","averageRating","numVotes"]
    keep += [c for c in df.columns if c.startswith("genre_")]
    keep = [c for c in keep if c in df.columns]
    out_df = df[keep].copy()

    # Guardar CSV limpio y reporte
    out_csv = out_dir / "dataset_cleaned.csv"
    out_df.to_csv(out_csv, index=False)
    logging.info("CSV limpio guardado en: %s", out_csv)

    report.update({
        "output_rows": len(out_df),
        "columns_after": list(out_df.columns),
        "n_nulls_per_column": {col: int(out_df[col].isna().sum()) for col in out_df.columns},
        "outlier_counts": {
            "numVotes_outliers": int(df["numVotes_outlier"].sum()) if "numVotes_outlier" in df.columns else 0,
            "rating_outliers": int(df["rating_outlier"].sum()) if "rating_outlier" in df.columns else 0
        },
        "imputed_columns": imputed,
        "time_seconds": time.time() - t0
    })
    with (out_dir / "data_quality_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    logging.info("Reporte guardado: %s", out_dir / "data_quality_report.json")
    logging.info("ETL limpieza completado en %.1f s", time.time() - t0)

if __name__ == "__main__":
    main()