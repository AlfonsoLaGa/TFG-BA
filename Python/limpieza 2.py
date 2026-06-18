# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 18:40:33 2026

@author: alfon
"""

import pandas as pd
from datetime import datetime

# --- CONFIGURACIÓN DE RUTAS ---
ENRIQUECIDO_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_enriquecido.csv"
FINAL_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_TFG.csv"
# -----------------------------

def clean_and_preprocess_data(df):
    """
    Realiza la limpieza y preprocesamiento de datos, conservando el 'tconst' para identificación.
    """
    print("--- 1. Limpieza y Preprocesamiento ---")
    
    # Nos aseguramos de que tconst no tenga nulos al principio
    df.dropna(subset=['tconst', 'release_date'], inplace=True)
    
    if df['popularity'].isnull().any():
        median_popularity = df['popularity'].median()
        df['popularity'].fillna(median_popularity, inplace=True)
    
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df.dropna(subset=['release_date'], inplace=True)
    current_year = datetime.now().year
    df['edad_pelicula'] = current_year - df['release_date'].dt.year
    
    lang_counts = df['original_language'].value_counts()
    rare_langs = lang_counts[lang_counts < 100].index
    df['original_language'] = df['original_language'].replace(rare_langs, 'Other')
    
    lang_dummies = pd.get_dummies(df['original_language'], prefix='lang', dtype=int)
    df = pd.concat([df, lang_dummies], axis=1)

    print("\n--- 2. Selección Final de Columnas ---")
    
    # ===== CAMBIO CLAVE AQUÍ =====
    # Añadimos 'tconst' a la lista de columnas a mantener.
    identificador = 'tconst'
    target = 'averageRating'
    
    features_to_keep = [
        'startYear', 'is_adult', 'n_directors', 'n_writers', 
        'n_actors_listed', 'popularity', 'edad_pelicula'
    ]
    
    genre_columns = [col for col in df.columns if col.startswith('genre_')]
    lang_columns = list(lang_dummies.columns)
    
    # Creamos la lista final de columnas, incluyendo el identificador
    final_columns = [identificador, target] + features_to_keep + genre_columns + lang_columns
    
    final_df = df[final_columns].copy() # Usamos .copy() para evitar warnings
    
    if 'is_adult' in final_df.columns:
        final_df.loc[:, 'is_adult'] = final_df['is_adult'].astype(int)
    
    # Convertimos las columnas de género a int por si acaso
    for col in genre_columns:
        final_df.loc[:, col] = final_df[col].astype(int)

    final_df.dropna(inplace=True)
    
    print("\nLimpieza completada. El dataset final incluye 'tconst' para identificación.")
    return final_df

def main():
    print(f"Cargando dataset enriquecido de: {ENRIQUECIDO_CSV_PATH}")
    df_enriquecido = pd.read_csv(ENRIQUECIDO_CSV_PATH, low_memory=False)
    
    df_limpio = clean_and_preprocess_data(df_enriquecido)
    
    print(f"\nGuardando dataset limpio y preprocesado en: {FINAL_CSV_PATH}")
    df_limpio.to_csv(FINAL_CSV_PATH, index=False)
    
    print("\n--- Resumen del DataFrame Final ---")
    print(f"El dataset final tiene {df_limpio.shape[0]} filas y {df_limpio.shape[1]} columnas.")
    print(df_limpio.head())

if __name__ == "__main__":
    main()