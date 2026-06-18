# -*- coding: utf-8 -*-
"""
Created on Tue Mar 31 21:19:09 2026

@author: alfon
"""

import pandas as pd
import os

# =============================================================================
# SCRIPT PARA LEER, LIMPIAR Y GUARDAR UN NUEVO CSV CORREGIDO
# =============================================================================

# --- 1. CONFIGURACIÓN ---
# ¡IMPORTANTE! Modifica estas dos líneas con tus rutas.

# Pega aquí la ruta completa a tu archivo CSV ORIGINAL.
ruta_archivo_original = r'C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_final_TFG_BA.csv'

# Elige la ruta y el nombre para el NUEVO archivo CSV que se va a crear.
# Es recomendable usar un nombre diferente para no perder el original.
ruta_archivo_corregido = r'C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_TFG_BA.csv'

# --- 2. INICIO DEL SCRIPT DE ACTUALIZACIÓN ---

print("Iniciando el proceso de limpieza y actualización del CSV...")

# Primero, comprobamos que el archivo original realmente existe.
if not os.path.isfile(ruta_archivo_original):
    print("--- ERROR ---")
    print("No se pudo encontrar el archivo de origen en la ruta que especificaste:")
    print(f"'{ruta_archivo_original}'")
    print("Por favor, revisa que la ruta esté bien escrita.")
else:
    try:
        # --- PASO A: LEER EL ARCHIVO ORIGINAL ---
        # Leemos el CSV usando el separador correcto (;) y forzando las columnas
        # problemáticas a ser leídas como texto para poder limpiarlas después.
        print(f"   -> Leyendo el archivo original: '{os.path.basename(ruta_archivo_original)}'...")
        
        columnas_a_limpiar = ['popularity', 'numVotes']
        dtype_map = {col: str for col in columnas_a_limpiar}

        df = pd.read_csv(
            ruta_archivo_original,
            sep=';', # Usamos punto y coma, como descubrimos que era el correcto.
            dtype=dtype_map,
            low_memory=False
        )
        print("   -> Archivo leído correctamente en memoria.")

        # --- PASO B: LIMPIAR LOS DATOS EN MEMORIA ---
        print("   -> Limpiando las columnas numéricas...")
        for col in columnas_a_limpiar:
            if col in df.columns:
                print(f"      - Procesando columna '{col}'...")
                # 1. Quitar las comas usadas como separador de miles.
                series_sin_comas = df[col].str.replace(',', '', regex=False)
                # 2. Convertir la columna de texto limpio a un formato numérico.
                df[col] = pd.to_numeric(series_sin_comas, errors='coerce')
        
        print("   -> Limpieza de datos completada.")

        # --- PASO C: GUARDAR EL NUEVO ARCHIVO CORREGIDO ---
        print(f"   -> Guardando el nuevo archivo limpio en: '{os.path.basename(ruta_archivo_corregido)}'...")
        
        # Usamos .to_csv() para guardar el DataFrame limpio en un nuevo archivo.
        df.to_csv(
            ruta_archivo_corregido,
            sep=';',         # Guardamos con punto y coma para mantener la consistencia.
            decimal=',',     # ¡IMPORTANTE! Guardamos con COMA como separador decimal.
            index=False      # MUY IMPORTANTE: para no añadir una columna de índice inútil.
        )
        
        print("\n---------------------------------------------------------")
        print("¡ÉXITO! El proceso ha finalizado.")
        print(f"Se ha creado un nuevo archivo CSV corregido en:")
        print(ruta_archivo_corregido)
        print("Este nuevo archivo está listo para ser usado en tus análisis.")
        print("---------------------------------------------------------")

    except Exception as e:
        print(f"\n--- ERROR INESPERADO ---")
        print(f"Ha ocurrido un problema durante el proceso: {e}")
