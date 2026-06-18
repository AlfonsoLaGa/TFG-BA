# -*- coding: utf-8 -*-
"""
Created on Tue Mar 31 18:09:50 2026

@author: alfon
"""

# =============================================================================
# SCRIPT ETL DEFINITIVO BASADO EN LA METODOLOGÍA DEL TFG (VERSIÓN FINAL)
#
# CORRECCIÓN FINAL:
# - El nombre del archivo JSON se construye usando el patrón exacto que has
#   proporcionado: "tmdb_summary_{tconst}.json".
# =============================================================================

import pandas as pd
import os
import json
import sys
import time

print("Iniciando el proceso ETL completo para la generación del dataset final...")
start_time = time.time()

# --- CONFIGURACIÓN ---
json_folder_path = 'tmdb_out/' 

# --- PASO 1: EXTRACCIÓN (CARGA DE DATOS DE IMDB) ---
print("\n[1/8] Cargando archivos de datos crudos de IMDb...")
try:
    basics_cols = ['tconst', 'titleType', 'startYear', 'runtimeMinutes', 'genres', 'isAdult']
    ratings_cols = ['tconst', 'averageRating', 'numVotes']
    principals_cols = ['tconst', 'category']
    crew_cols = ['tconst', 'directors', 'writers']
    
    df_basics = pd.read_csv('title.basics.tsv', sep='\t', usecols=basics_cols, na_values=r'\N', on_bad_lines='skip', dtype={'isAdult': 'str'})
    df_ratings = pd.read_csv('title.ratings.tsv', sep='\t', usecols=ratings_cols, na_values=r'\N', on_bad_lines='skip')
    df_principals = pd.read_csv('title.principals.tsv', sep='\t', usecols=principals_cols, na_values=r'\N', on_bad_lines='skip')
    df_crew = pd.read_csv('title.crew.tsv', sep='\t', usecols=crew_cols, na_values=r'\N', on_bad_lines='skip')
    
    print("   -> Archivos de IMDb cargados.")

except FileNotFoundError as e:
    print(f"\nERROR CRÍTICO: No se encontró el archivo '{e.filename}'. Asegúrate de que los .tsv están presentes.")
    sys.exit()

# --- PASO 2: LIMPIEZA INICIAL Y PRE-UNIÓN DE IMDB ---
print("\n[2/8] Realizando limpieza inicial de datos de IMDb...")
df_basics = df_basics[df_basics['titleType'] == 'movie'].copy()
df_basics['startYear'] = pd.to_numeric(df_basics['startYear'], errors='coerce')
df_ratings['averageRating'] = pd.to_numeric(df_ratings['averageRating'], errors='coerce')
df_ratings['numVotes'] = pd.to_numeric(df_ratings['numVotes'], errors='coerce')
df_imdb = pd.merge(df_basics, df_ratings, on='tconst', how='inner')
print(f"   -> Se procesarán {len(df_imdb)} películas de IMDb.")

# --- PASO 3: EXTRACCIÓN DE DATOS DESDE ARCHIVOS JSON ---
print(f"\n[3/8] Extrayendo datos de la carpeta de JSONs ('{json_folder_path}')...")
if not os.path.isdir(json_folder_path):
    print(f"\nERROR CRÍTICO: La carpeta '{json_folder_path}' no existe.")
    sys.exit()

tmdb_data_list = []
total_movies = len(df_imdb)
for i, row in enumerate(df_imdb.itertuples()):
    tconst = row.tconst
    
    # === MODIFICACIÓN CLAVE ===
    # Se construye el nombre del archivo con el prefijo y sufijo correctos.
    file_name = f"tmdb_summary_{tconst}.json"
    json_file_path = os.path.join(json_folder_path, file_name)
    # ==========================

    if os.path.exists(json_file_path):
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                popularity = data.get('popularity', None)
                original_language = data.get('original_language', None)
                tmdb_data_list.append({
                    'tconst': tconst,
                    'popularity': popularity,
                    'original_language': original_language
                })
        except (json.JSONDecodeError, KeyError):
            continue
    
    if (i + 1) % 5000 == 0:
        print(f"      Procesados {i + 1}/{total_movies} archivos JSON...")

df_tmdb = pd.DataFrame(tmdb_data_list)
if df_tmdb.empty:
    print("\nADVERTENCIA CRÍTICA: No se pudo extraer datos de NINGÚN archivo JSON con el patrón 'tmdb_summary_{tconst}.json'.")
    print("Por favor, verifica que los nombres de archivo y la ruta de la carpeta ('json_folder_path') son correctos.")
    # Creamos un DataFrame vacío con las columnas esperadas para evitar el KeyError
    df_tmdb = pd.DataFrame(columns=['tconst', 'popularity', 'original_language'])
else:
    print(f"   -> ¡Éxito! Se extrajo información de {len(df_tmdb)} archivos JSON.")


# --- PASO 4: UNIÓN FINAL Y GESTIÓN DE NULOS ---
print("\n[4/8] Uniendo todos los datos y gestionando valores nulos...")
df_final = pd.merge(df_imdb, df_tmdb, on='tconst', how='left')
df_final.dropna(subset=['genres', 'startYear'], inplace=True)
# Se calcula la mediana solo si la columna 'popularity' no está completamente vacía
if not df_final['popularity'].isnull().all():
    popularity_median = df_final['popularity'].median()
    df_final['popularity'].fillna(popularity_median, inplace=True)
else:
    print("   -> ADVERTENCIA: La columna 'popularity' está vacía. No se pudo imputar la mediana.")
print("   -> Unión y gestión de nulos completada.")


# --- PASO 5: INGENIERÍA DE CARACTERÍSTICAS ---
print("\n[5/8] Creando nuevas características (Feature Engineering)...")
current_year = 2024
df_final['edad_pelicula'] = current_year - df_final['startYear']
df_crew.fillna({'directors': '', 'writers': ''}, inplace=True)
df_crew['n_directors'] = df_crew['directors'].apply(lambda x: len(x.split(',')) if x else 0)
df_crew['n_writers'] = df_crew['writers'].apply(lambda x: len(x.split(',')) if x else 0)
actores_principales = df_principals[df_principals['category'].isin(['actor', 'actress'])]
conteo_actores = actores_principales.groupby('tconst').size().reset_index(name='n_actors_listed')
df_final = pd.merge(df_final, df_crew[['tconst', 'n_directors', 'n_writers']], on='tconst', how='left')
df_final = pd.merge(df_final, conteo_actores, on='tconst', how='left')
for col in ['n_directors', 'n_writers', 'n_actors_listed']:
    df_final[col] = df_final[col].fillna(0).astype(int)
df_final['is_adult'] = df_final['isAdult'].astype('Int64') # Usamos Int64 para permitir nulos si los hubiera antes de convertir
print("   -> Características de ingeniería creadas.")


# --- PASO 6: CODIFICACIÓN DE VARIABLES CATEGÓRICAS ---
print("\n[6/8] Aplicando One-Hot Encoding a géneros e idiomas...")
genres_dummies = df_final['genres'].str.get_dummies(sep=',')
genres_dummies = genres_dummies.add_prefix('genre_')
df_final = pd.concat([df_final, genres_dummies], axis=1)
# Manejar el caso de que 'original_language' esté vacío
if 'original_language' in df_final.columns and not df_final['original_language'].isnull().all():
    lang_counts = df_final['original_language'].value_counts()
    rare_langs = lang_counts[lang_counts < 100].index
    df_final['original_language'] = df_final['original_language'].replace(rare_langs, 'Other')
    lang_dummies = pd.get_dummies(df_final['original_language'], prefix='lang')
    df_final = pd.concat([df_final, lang_dummies], axis=1)
df_final.drop(columns=['genres', 'original_language', 'titleType', 'isAdult'], inplace=True, errors='ignore')
print("   -> Codificación completada.")


# --- PASO 7: FILTRADO ESTRATÉGICO FINAL ---
print("\n[7/8] Aplicando filtros estratégicos finales...")
print(f"   -> Filas antes de filtros: {len(df_final)}")
df_final = df_final[df_final['startYear'] >= 1990]
print(f"   -> Filas después de filtro de año (>= 1990): {len(df_final)}")
df_final = df_final[df_final['numVotes'] >= 1000]
print(f"   -> Filas después de filtro de votos (>= 1000): {len(df_final)}")


# --- PASO 8: ALMACENAMIENTO DEL DATASET FINAL ---
nombre_archivo_salida = 'dataset_final_TFG.csv'
print(f"\n[8/8] Guardando el dataset final en '{nombre_archivo_salida}'...")
df_final['startYear'] = df_final['startYear'].astype(int)
df_final.to_csv(nombre_archivo_salida, index=False)

final_shape = df_final.shape
print("\n=============================================================================")
print(f"¡PROCESO ETL COMPLETADO CON ÉXITO en {time.time() - start_time:.2f} segundos!")
print(f"El dataset final '{nombre_archivo_salida}' ha sido generado.")
print(f"Dimensiones finales del dataset: {final_shape[0]} filas y {final_shape[1]} columnas.")
print("=============================================================================")
