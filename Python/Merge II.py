# -*- coding: utf-8 -*-
"""
Created on Tue Mar 24 18:08:44 2026

@author: alfon
"""


import json
import pandas as pd
from pathlib import Path

# --- CONFIGURACIÓN DE RUTAS ---
ORIGINAL_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\etl_output\dataset_cleaned.csv"
JSON_DIR_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\tmdb_out"
FINAL_CSV_PATH = r"C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_enriquecido.csv"
# -----------------------------

def main():
    """
    Combina el CSV original con los datos de TMDb de forma eficiente,
    ideal para directorios con muchos archivos.
    """
    json_dir = Path(JSON_DIR_PATH)
    
    if not json_dir.is_dir():
        print(f"Error: El directorio especificado no existe: {json_dir}")
        return

    # 1. Usar un iterador (iterdir) en lugar de glob para ser más eficiente
    print(f"Buscando y procesando archivos en: {json_dir}")
    tmdb_data = []
    
    # Obtenemos una lista de todos los archivos para poder mostrar el progreso
    # Esto puede tardar un poco, pero es solo para la UI.
    all_files_in_dir = list(json_dir.iterdir())
    summary_files = [f for f in all_files_in_dir if f.name.startswith("tmdb_summary_") and f.name.endswith(".json")]
    total_files = len(summary_files)

    if total_files == 0:
        print("Error: No se encontraron archivos 'tmdb_summary_*.json' en el directorio.")
        return

    print(f"Se encontraron {total_files} archivos JSON de resumen. Procesando...")

    for i, file_path in enumerate(summary_files):
        # Imprimir progreso para saber que no está bloqueado
        print(f"Procesando archivo {i + 1}/{total_files}: {file_path.name}", end='\r')
        
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
                tmdb_data.append(data)
            except json.JSONDecodeError:
                print(f"\nAdvertencia: No se pudo leer el archivo JSON: {file_path}")

    print("\nLectura de archivos JSON completada.")
    
    # 2. Convertir la lista de datos de TMDb en un DataFrame
    if not tmdb_data:
        print("No se encontraron datos de TMDb para procesar. Saliendo.")
        return
        
    tmdb_df = pd.DataFrame(tmdb_data)
    print("\nColumnas obtenidas de TMDb:")
    print(tmdb_df.info())

    # 3. Leer el archivo CSV original
    print(f"\nLeyendo el archivo CSV original de: {ORIGINAL_CSV_PATH}")
    original_df = pd.read_csv(ORIGINAL_CSV_PATH)
    print("\nInformación del DataFrame original:")
    print(original_df.info())

    # 4. Combinar (merge) los dos DataFrames
    print("\nCombinando los datos usando la columna 'tconst'...")
    final_df = pd.merge(original_df, tmdb_df, on='tconst', how='left')

    # 5. Guardar el resultado
    print(f"\nGuardando el archivo combinado en: {FINAL_CSV_PATH}")
    final_df.to_csv(FINAL_CSV_PATH, index=False, encoding='utf-8-sig')
    
    print("\n¡Proceso completado con éxito!")
    print("Resumen del DataFrame final:")
    print(final_df.info())

if __name__ == "__main__":
    main()
