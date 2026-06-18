# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 18:54:20 2026

@author: alfon
"""

import pandas as pd
from datetime import datetime

# --- CONFIGURACIÓN DE RUTAS ---
ENRIQUECIDO_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_enriquecido.csv"
# ===== CAMBIO CLAVE AQUÍ =====
# Apuntamos al archivo correcto que sí contiene 'numVotes'
FEATURES_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\ratings_movies.csv"
FINAL_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_final_para_modelo.csv"


VOTOS_MINIMOS = 1000
AÑO_MINIMO = 1990


def create_final_dataset():
    """
    Script todo-en-uno para limpiar, preprocesar y filtrar el dataset.
    Genera el archivo final listo para el entrenamiento del modelo.
    """
    # 1. CARGA DE DATOS
    print("--- Paso 1: Cargando Datasets ---")
    df_enriquecido = pd.read_csv(ENRIQUECIDO_CSV_PATH, low_memory=False)
    
    # Leemos del archivo correcto usando la nueva ruta
    print(f"Leyendo 'numVotes' desde: {FEATURES_CSV_PATH}")
    df_votos = pd.read_csv(FEATURES_CSV_PATH, usecols=['tconst', 'numVotes'])
    
    print(f"Dataset enriquecido cargado con {len(df_enriquecido)} filas.")

    # 2. LIMPIEZA Y PREPROCESAMIENTO
    print("\n--- Paso 2: Limpiando y Preprocesando Datos ---")
    df = df_enriquecido.dropna(subset=['tconst', 'release_date']).copy()
    
    if df['popularity'].isnull().any():
        median_popularity = df['popularity'].median()
        df['popularity'].fillna(median_popularity, inplace=True)
    
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df.dropna(subset=['release_date'], inplace=True)
    
    df['edad_pelicula'] = datetime.now().year - df['release_date'].dt.year
    
    lang_counts = df['original_language'].value_counts()
    rare_langs = lang_counts[lang_counts < 100].index
    df['original_language'] = df['original_language'].replace(rare_langs, 'Other')
    
    lang_dummies = pd.get_dummies(df['original_language'], prefix='lang', dtype=int)
    df = pd.concat([df, lang_dummies], axis=1)
    
    print("Limpieza y creación de variables completada.")

    # 3. ENRIQUECIMIENTO CON VOTOS Y FILTRADO
    print("\n--- Paso 3: Uniendo Votos y Aplicando Filtros ---")
    df_completo = pd.merge(df, df_votos, on='tconst', how='left')
    
    print(f"Tamaño antes de filtrar: {len(df_completo)} películas.")
    
    # Aplicar filtros (ahora 'numVotes' existirá y no dará error)
    df_filtrado = df_completo[
        (df_completo['numVotes'] >= VOTOS_MINIMOS) &
        (df_completo['startYear'] >= AÑO_MINIMO)
    ].copy()
    
    print(f"Tamaño después de filtrar (votos >= {VOTOS_MINIMOS}, año >= {AÑO_MINIMO}): {len(df_filtrado)} películas.")

    # 4. SELECCIÓN FINAL DE COLUMNAS
    print("\n--- Paso 4: Seleccionando Columnas Finales ---")
    identificador = 'tconst'
    target = 'averageRating'
    features_to_keep = [
        'startYear', 'is_adult', 'n_directors', 'n_writers', 
        'n_actors_listed', 'popularity', 'edad_pelicula'
    ]
    genre_columns = [col for col in df.columns if col.startswith('genre_')]
    lang_columns = list(lang_dummies.columns)
    
    final_columns = [identificador, target] + features_to_keep + genre_columns + lang_columns
    df_final = df_filtrado[final_columns]
    
    # Asegurar tipos de datos correctos (1/0)
    df_final['is_adult'] = df_final['is_adult'].astype(int)
    for col in genre_columns:
        df_final[col] = df_final[col].astype(int)

    df_final.dropna(inplace=True)

    # 5. GUARDADO FINAL
    print("\n--- Paso 5: Guardando Dataset Final ---")
    df_final.to_csv(FINAL_CSV_PATH, index=False)
    
    print("\n¡PROCESO COMPLETADO!")
    print(f"Dataset final guardado en: {FINAL_CSV_PATH}")
    print(f"Contiene {df_final.shape[0]} filas y {df_final.shape[1]} columnas.")
    print("Este archivo está listo para ser usado en el entrenamiento del modelo.")

if __name__ == "__main__":
    create_final_dataset()