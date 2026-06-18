# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 18:29:04 2026

@author: alfon
"""

import pandas as pd
from datetime import datetime


ENRIQUECIDO_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_enriquecido.csv"
FINAL_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_final.csv"


def clean_and_preprocess_data(df):
    
    
    print("--- 1. Inicio: Análisis de Valores Nulos ---")
    print(df.isnull().sum())
    
    # Estrategia para valores nulos
    # Eliminar filas donde 'release_date' es nulo, ya que es crucial.
    df.dropna(subset=['release_date'], inplace=True)
    
    # Imputar 'popularity' con la mediana
    if df['popularity'].isnull().any():
        median_popularity = df['popularity'].median()
        df['popularity'].fillna(median_popularity, inplace=True)
    
    print("\n--- 2. Ingeniería de Características: Creando 'edad_pelicula' ---")
    # Convertir 'release_date' a formato de fecha, los errores se convertirán en NaT (Not a Time)
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df.dropna(subset=['release_date'], inplace=True) # Eliminar filas si la conversión falló
    
    current_year = datetime.now().year
    df['edad_pelicula'] = current_year - df['release_date'].dt.year
    print("Variable 'edad_pelicula' creada.")

    print("\n--- 3. Preprocesamiento de 'original_language' ---")
    # Agrupar idiomas con pocas películas en una categoría 'Other' para simplificar
    lang_counts = df['original_language'].value_counts()
    # Umbral: cualquier idioma con menos de 100 películas se considera 'raro'
    rare_langs = lang_counts[lang_counts < 100].index
    df['original_language'] = df['original_language'].replace(rare_langs, 'Other')
    
    print("Idiomas minoritarios agrupados en 'Other'. Distribución de los principales:")
    print(df['original_language'].value_counts().head())

    # Aplicar One-Hot Encoding a la columna de idiomas simplificada
    lang_dummies = pd.get_dummies(df['original_language'], prefix='lang')
    df = pd.concat([df, lang_dummies], axis=1)
    print(f"Se crearon {len(lang_dummies.columns)} columnas de idioma.")

    print("\n--- 4. Selección Final de Columnas ---")
    # Definir la variable objetivo y las características que usará el modelo
    target = 'averageRating'
    
    # Lista de columnas originales que queremos conservar
    features_to_keep = [
        'startYear', 'is_adult', 'n_directors', 'n_writers', 
        'n_actors_listed', 'popularity', 'edad_pelicula'
    ]
    
    # Detectar automáticamente las columnas de género ya existentes
    genre_columns = [col for col in df.columns if col.startswith('genre_')]
    print(f"Se detectaron {len(genre_columns)} columnas de género existentes.")
    
    # Lista de todas las nuevas columnas dummy de idioma que creamos
    lang_columns = list(lang_dummies.columns)
    
    final_columns = [target] + features_to_keep + genre_columns + lang_columns
    
    # Crear el DataFrame final solo con las columnas necesarias
    final_df = df[final_columns]
    
    # Eliminar cualquier fila que todavía pueda tener algún nulo en las columnas seleccionadas
    final_df.dropna(inplace=True)
    
    print("\nLimpieza completada. El dataset final está listo para el modelo.")
    return final_df

def main():
    """
    Función principal para cargar, limpiar y guardar los datos.
    """
    print(f"Cargando dataset enriquecido de: {ENRIQUECIDO_CSV_PATH}")
    # Especificamos dtype=False para evitar un warning de tipos mixtos si lo hubiera
    df_enriquecido = pd.read_csv(ENRIQUECIDO_CSV_PATH, low_memory=False)
    
    df_limpio = clean_and_preprocess_data(df_enriquecido)
    
    print(f"\nGuardando dataset limpio y preprocesado en: {FINAL_CSV_PATH}")
    df_limpio.to_csv(FINAL_CSV_PATH, index=False)
    
    print("\n--- Resumen del DataFrame Final ---")
    print(f"El dataset final tiene {df_limpio.shape[0]} filas y {df_limpio.shape[1]} columnas.")
    print("Información de las columnas:")
    df_limpio.info()
    print("\nPrimeras 5 filas del dataset final:")
    print(df_limpio.head())


if __name__ == "__main__":
    main()