# -*- coding: utf-8 -*-
"""
Created on Tue Mar 31 20:46:01 2026

@author: alfon
"""

import pandas as pd
import os

# --- CONFIGURACIÓN ---
# Pega aquí la ruta completa a tu archivo CSV.
# Recuerda usar la 'r' al principio para evitar errores con las barras de Windows.
file_path = r'C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_final_TFG_BA.csv'

# --- INICIO DEL SCRIPT ---

# Primero, una comprobación para asegurar que el archivo existe.
if not os.path.isfile(file_path):
    print("ERROR: No se pudo encontrar el archivo en la ruta especificada.")
    print(f"Ruta buscada: '{file_path}'")
else:
    try:
        # Definimos los nombres del archivo de salida temporal y el de respaldo.
        output_file_path = file_path + '.tmp'
        
        print("Archivo encontrado. Iniciando procesamiento por trozos (chunks)...")
        print("Esto puede tardar varios minutos en archivos muy grandes, pero no se quedará 'pillado'.")

        # Creamos un iterador que leerá el CSV en trozos de 50,000 filas.
        chunk_iterator = pd.read_csv(file_path, chunksize=50000)
        
        is_first_chunk = True

        # Procesamos el archivo trozo por trozo.
        for i, chunk in enumerate(chunk_iterator):
            print(f"   -> Procesando chunk #{i+1}...")
            
            # Buscamos columnas booleanas SÓLO en este chunk.
            columns_to_convert = [col for col in chunk.columns if chunk[col].dtype == 'bool']

            if columns_to_convert:
                # Convertimos las columnas encontradas a enteros (1/0).
                for col in columns_to_convert:
                    chunk[col] = chunk[col].astype(int)
            
            # Guardamos el chunk procesado.
            if is_first_chunk:
                # Para el primer chunk, creamos el archivo y guardamos la cabecera.
                chunk.to_csv(output_file_path, index=False, mode='w')
                is_first_chunk = False
            else:
                # Para los siguientes, los añadimos al archivo sin la cabecera.
                chunk.to_csv(output_file_path, index=False, mode='a', header=False)

        print("\nProcesamiento de todos los chunks completado.")
        print("Finalizando y reemplazando el archivo original...")

        # Una vez terminado el bucle, el archivo temporal está completo.
        # Ahora, eliminamos el archivo original y renombramos el temporal.
        os.remove(file_path)
        os.rename(output_file_path, file_path)

        print("\n¡ÉXITO! El archivo ha sido corregido eficientemente y guardado en la misma ruta.")

    except Exception as e:
        print(f"\nHa ocurrido un error inesperado durante el proceso: {e}")
        # Si hay un error, intentamos limpiar el archivo temporal si existe.
        if os.path.exists(output_file_path):
            os.remove(output_file_path)
