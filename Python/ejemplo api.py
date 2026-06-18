# -*- coding: utf-8 -*-
"""
Created on Thu Mar 26 19:53:50 2026

@author: alfon
"""

import requests


API_KEY = "a1d376adf536ea460bbdf5c53415d8cf" 

IMDB_ID = "tt0468569" 

url = f"https://api.themoviedb.org/3/find/{IMDB_ID}?api_key={API_KEY}&language=en-US&external_source=imdb_id"

response = requests.get(url)

if response.status_code == 200:
    data = response.json()
      
    if data['movie_results']:
        movie_data = data['movie_results'][0]
        popularity = movie_data.get('popularity')
        release_date = movie_data.get('release_date')
        original_language = movie_data.get('original_language')
        title = movie_data.get('title')
        
        print(f"Película encontrada: {movie_data.get('title')}")
        print(f"Índice de Popularidad: {popularity}")
        print(f"Fecha de Estreno: {release_date}")
        print(f"Lengua original: {original_language}")
        print(f"Título: {title}")
    else:
        print("No se encontraron resultados para esa película.")

