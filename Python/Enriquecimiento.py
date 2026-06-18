# -*- coding: utf-8 -*-
"""
Created on Fri Mar 20 21:06:15 2026

@author: alfon
"""

#!/usr/bin/env python3
import os
import sys
import time
import json
import argparse
from pathlib import Path
import requests
import pandas as pd


API_KEY = "a1d376adf536ea460bbdf5c53415d8cf"  
INPUT_CSV = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\etl_output\dataset_cleaned.csv"
OUT_DIR = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\tmdb_out"
SLEEP_DEFAULT = 0.4
TIMEOUT = 30
MAX_RETRIES = 4


def get_api_key(cli_key=None):
    return cli_key or API_KEY or os.getenv("TMDB_API_KEY")

def make_request(url, params=None, headers=None):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
            if r.status_code == 429:
                retry_after = int(r.headers.get("Retry-After", "5"))
                time.sleep(retry_after + 1)
                continue
            r.raise_for_status()
            return r
        except requests.exceptions.RequestException:
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Failed request after retries")

def ensure_dirs(base):
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    (p / "raw_json").mkdir(parents=True, exist_ok=True)
    return p

def process_row(tconst, api_key, out_dir, sleep):
    imdb_id = tconst.strip()
    if not imdb_id:
        return {"tconst": tconst, "status": "empty"}
    raw_path = Path(out_dir) / "raw_json" / f"find_{imdb_id}.json"
    if raw_path.exists():
        return {"tconst": tconst, "status": "skipped_exists"}
    url = f"https://api.themoviedb.org/3/find/{imdb_id}"
    params = {"api_key": api_key, "external_source": "imdb_id"}
    try:
        r = make_request(url, params=params)
    except Exception as e:
        return {"tconst": tconst, "status": "error_request", "error": str(e)}
    data = r.json()
    raw_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    movie_results = data.get("movie_results", [])
    if movie_results:
        movie = movie_results[0]
        summary_path = Path(out_dir) / f"tmdb_summary_{imdb_id}.json"
        summary = {
            "tconst": imdb_id,
            "tmdb_id": movie.get("id"),
            "title": movie.get("title"),
            "release_date": movie.get("release_date"),
            "original_language": movie.get("original_language"),
            "popularity": movie.get("popularity")
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        status = "matched"
    else:
        status = "no_match"
    time.sleep(sleep)
    return {"tconst": tconst, "status": status}

def main():
    parser = argparse.ArgumentParser(description="Enriquecer dataset con TMDb")
    parser.add_argument("--input", default=INPUT_CSV, help="CSV de entrada con columna tconst")
    parser.add_argument("--out_dir", default=OUT_DIR, help="Directorio de salida")
    parser.add_argument("--api_key", default=None, help="API key (opcional)")
    parser.add_argument("--sleep", type=float, default=SLEEP_DEFAULT, help="Segundos entre peticiones")
    args = parser.parse_args()

    api_key = get_api_key(args.api_key)
    if not api_key:
        print("No API key encontrada. Pega tu API key en la variable API_KEY o pasa --api_key.")
        sys.exit(1)

    outp = ensure_dirs(args.out_dir)

    df = pd.read_csv(args.input)
    if "tconst" not in df.columns:
        print("La CSV no contiene columna 'tconst'.")
        sys.exit(1)

    tconsts = df["tconst"].dropna().astype(str).unique().tolist()
    results = []
    total = len(tconsts)
    for idx, t in enumerate(tconsts, start=1):
        print(f"Procesando {idx}/{total}: {t}", end="\r")
        res = process_row(t, api_key, outp, args.sleep)
        results.append(res)
    print()  # nueva línea al terminar

    summary = {"total": total, "results": results}
    (outp / "tmdb_enrich_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Hecho. Resumen guardado en:", outp / "tmdb_enrich_summary.json")

if __name__ == "__main__":
    main()