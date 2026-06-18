# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 21:24:34 2026

@author: alfon
"""


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 

FINAL_CSV_PATH = r'C:\Users\alfon\OneDrive\Escritorio\CUARTO DE CARRERA\TFG\dataset_final_TFG.csv' 

# 2. AÑADE ESTA LÍNEA JUSTO DEBAJO PARA CARGAR LOS DATOS
print(f"Cargando el dataset final desde: {FINAL_CSV_PATH}")
df_final = pd.read_csv(FINAL_CSV_PATH)


# --- Gráfico 1: Mapa de Calor de Correlaciones (Solución B) ---

print("\nGenerando Mapa de Calor de Correlaciones...")

# Seleccionar las columnas numéricas para el análisis
columnas_para_heatmap = [
    'averageRating', 
    'popularity', 
    'startYear', 
    'edad_pelicula', 
    'n_directors', 
    'n_writers', 
    'n_actors_listed'
]
correlation_matrix = df_final[columnas_para_heatmap].corr()

# Crear la figura y los ejes con matplotlib
fig, ax = plt.subplots(figsize=(12, 10))
# Usar 'imshow' para dibujar el mapa de calor
im = ax.imshow(correlation_matrix, cmap='coolwarm')

# Crear la barra de color
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel("Nivel de Correlación", rotation=-90, va="bottom")

# Configurar las etiquetas de los ejes
num_vars = len(columnas_para_heatmap)
ax.set_xticks(np.arange(num_vars))
ax.set_yticks(np.arange(num_vars))
ax.set_xticklabels(columnas_para_heatmap)
ax.set_yticklabels(columnas_para_heatmap)

# Rotar las etiquetas del eje X para que sean legibles
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Añadir los valores numéricos de correlación en cada celda
for i in range(num_vars):
    for j in range(num_vars):
        text = ax.text(j, i, f"{correlation_matrix.iloc[i, j]:.2f}",
                       ha="center", va="center", color="black") # Color negro para mejor contraste

ax.set_title("Mapa de Calor de Correlaciones Numéricas (Matplotlib)", fontsize=16)
fig.tight_layout()
plt.show()


# --- Gráfico 2: Histogramas de Distribución para Variables Numéricas ---

print("\nGenerando Histogramas de Distribución...")

# Usamos la función .hist() de pandas, que es una forma rápida de crear
# histogramas con matplotlib para cada columna.
df_final[columnas_para_heatmap].hist(bins=30, figsize=(18, 12), layout=(3, 3), color='skyblue', edgecolor='black')

# Añadir un título general a toda la figura de histogramas
plt.suptitle('Distribución de las Variables Numéricas', fontsize=20, y=1.02)
plt.tight_layout() # Ajusta el espaciado para que no se superpongan los títulos
plt.show()


# --- Gráfico 3: Gráfico de Dispersión (Scatter Plot) ---

print("\nGenerando Gráfico de Dispersión...")

# Analizaremos la relación entre el año de estreno y la calificación promedio
plt.figure(figsize=(12, 7))

# Usamos alpha=0.2 para manejar la superposición de puntos (overplotting)
# al haber muchos datos, las zonas más oscuras indican mayor densidad.
plt.scatter(df_final['startYear'], df_final['averageRating'], alpha=0.2)

plt.title('Relación entre Año de Estreno y Calificación Promedio', fontsize=16)
plt.xlabel('Año de Estreno', fontsize=12)
plt.ylabel('Calificación Promedio (Rating)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()
