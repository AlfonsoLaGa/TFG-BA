# -*- coding: utf-8 -*-
"""
Created on Tue Mar 31 21:57:30 2026

@author: alfon
"""

import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# SCRIPT FINAL DE ANÁLISIS Y VISUALIZACIÓN
# Adaptado para la estructura de datos final del TFG
# =============================================================================

# --- 1. CONFIGURACIÓN ---
# ¡MUY IMPORTANTE! Pega aquí la ruta completa a tu archivo CSV corregido.
ruta_al_dataset = r'C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_TFG_BA.csv'

# --- 2. CARGA DE DATOS ---
try:
    print(f"Cargando el dataset desde: '{ruta_al_dataset}'")
    # Asumimos que el archivo sigue usando punto y coma (;) y coma decimal (,)
    df = pd.read_csv(ruta_al_dataset, sep=';', decimal=',')
    print("¡Dataset cargado con éxito!")
    print("-" * 50)

    # --- 3. TABLA DE ESTADÍSTICAS (GUARDADA EN UNA VARIABLE) ---
    print("\nGenerando la tabla de estadísticas descriptivas...")
    
    # Seleccionamos las columnas numéricas relevantes de tu dataset
    columnas_numericas = [
        'startYear', 'runtimeMinutes', 'averageRating', 'numVotes', 
        'popularity', 'edad_pelicula', 'n_directors', 
        'n_writers', 'n_actors_listed'
    ]
    
    # Creamos la tabla y la guardamos en la variable 'tabla_estadisticas'
    tabla_estadisticas = df[columnas_numericas].describe().round(2)
    
    print("La tabla de estadísticas ha sido creada y guardada en la variable 'tabla_estadisticas'.")
    print("\n--- CONTENIDO DE LA TABLA DE ESTADÍSTICAS ---\n")
    print(tabla_estadisticas)
    print("-" * 50)

    # --- 4. GENERACIÓN DE 5 GRÁFICOS CLAVE ---
    print("\nGenerando los 5 gráficos con Matplotlib...\n")

    # ----- GRÁFICO 1: Distribución de las Calificaciones (averageRating) -----
    plt.figure(figsize=(10, 6))
    plt.hist(df['averageRating'].dropna(), bins=40, color='royalblue', edgecolor='black')
    plt.title('Gráfico 1: Distribución de las Calificaciones de las Películas', fontsize=16)
    plt.xlabel('Calificación Promedio', fontsize=12)
    plt.ylabel('Número de Películas', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

    # ----- GRÁFICO 2: Relación entre Calificación y Número de Votos -----
    plt.figure(figsize=(10, 6))
    plt.scatter(df['numVotes'], df['averageRating'], alpha=0.5, color='green', edgecolor=None)
    plt.xscale('log') # Escala logarítmica es esencial para visualizar bien los votos
    plt.title('Gráfico 2: Relación entre Calificación y Número de Votos', fontsize=16)
    plt.xlabel('Número de Votos (Escala Logarítmica)', fontsize=12)
    plt.ylabel('Calificación Promedio', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

    # ----- GRÁFICO 3: Relación entre Calificación y Popularidad -----
    plt.figure(figsize=(10, 6))
    plt.scatter(df['popularity'], df['averageRating'], alpha=0.5, color='purple', edgecolor=None)
    plt.xscale('log') # Escala logarítmica también es útil para popularidad
    plt.title('Gráfico 3: Relación entre Calificación y Popularidad', fontsize=16)
    plt.xlabel('Índice de Popularidad (Escala Logarítmica)', fontsize=12)
    plt.ylabel('Calificación Promedio', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

    # ----- GRÁFICO 4: Los 10 Géneros Más Comunes -----
    # Buscamos todas las columnas que empiezan con 'genre_'
    columnas_genero = [col for col in df.columns if col.startswith('genre_')]
    conteo_generos = df[columnas_genero].sum()
    
    # Limpiamos los nombres para el gráfico (quitamos 'genre_')
    conteo_generos.index = conteo_generos.index.str.replace('genre_', '')
    top_10_generos = conteo_generos.nlargest(10)
    
    plt.figure(figsize=(12, 8))
    plt.barh(top_10_generos.index, top_10_generos.values, color='darkcyan')
    plt.gca().invert_yaxis() # Pone el más común arriba
    plt.title('Gráfico 4: Top 10 Géneros Cinematográficos Más Comunes', fontsize=16)
    plt.xlabel('Cantidad de Películas', fontsize=12)
    plt.ylabel('Género', fontsize=12)
    plt.show()

    # ----- GRÁFICO 5: Los 10 Idiomas Más Comunes -----
    # Buscamos todas las columnas que empiezan con 'lang_'
    columnas_lengua = [col for col in df.columns if col.startswith('lang_')]
    conteo_lenguas = df[columnas_lengua].sum()
    
    # Limpiamos los nombres para el gráfico (quitamos 'lang_')
    conteo_lenguas.index = conteo_lenguas.index.str.replace('lang_', '')
    top_10_lenguas = conteo_lenguas.nlargest(10)
    
    plt.figure(figsize=(12, 8))
    plt.barh(top_10_lenguas.index, top_10_lenguas.values, color='firebrick')
    plt.gca().invert_yaxis() # Pone el más común arriba
    plt.title('Gráfico 5: Top 10 Idiomas Más Comunes en el Dataset', fontsize=16)
    plt.xlabel('Cantidad de Películas', fontsize=12)
    plt.ylabel('Idioma', fontsize=12)
    plt.show()

except FileNotFoundError:
    print("-" * 50)
    print("--- ERROR ---")
    print(f"No se ha podido encontrar el archivo en la ruta especificada:\n'{ruta_al_dataset}'")
    print("Por favor, revisa que la ruta sea correcta y que el archivo exista.")
except Exception as e:
    print(f"Ha ocurrido un error inesperado durante la ejecución: {e}")
