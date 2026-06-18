# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 20:50:15 2026

@author: alfon
"""
import pandas as pd

FINAL_CSV_PATH = r'C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_final_TFG.csv' 

# 2. AÑADE ESTA LÍNEA JUSTO DEBAJO PARA CARGAR LOS DATOS
print(f"Cargando el dataset final desde: {FINAL_CSV_PATH}")
df_final = pd.read_csv(FINAL_CSV_PATH)

# Asegúrate de que solo incluyes las columnas numéricas que quieres describir
columnas_numericas = ['averageRating', 'startYear', 'popularity', 'edad_pelicula', 'n_directors', 'n_writers', 'n_actors_listed']

# Genera la tabla descriptiva
tabla_descriptiva = df_final[columnas_numericas].describe()

# Imprime la tabla para poder copiarla
print(tabla_descriptiva)