"""
Collecte complète : la page Wikipedia d'avant la sortie, pour les 3 449 films 2005–2016.

Ce script remplit le cache local (data/raw/wiki_cache/) en appelant collect_film pour chaque film,
une requête à la fois, avec les règles de politesse de wiki_scraper.py. Il dure environ 5 heures.
Il peut être interrompu et relancé sans rien perdre : un film déjà dans le cache ne génère aucune requête.

Le notebook 03_scraping.ipynb relit ensuite les résultats depuis le cache, en quelques secondes.

Lancement (depuis le dossier notebooks/) :  ../.venv/bin/python collect_all.py
"""

import time

import pandas as pd

from protocol import load_movies
from wiki_scraper import collect_film

# Les 3 449 films, avec leur date de sortie complète (fichier brut de Kaggle)
movies = load_movies()
raw = pd.read_csv("../data/raw/movies_metadata.csv", usecols=["imdb_id", "release_date"], low_memory=False)
movies = movies.merge(raw.drop_duplicates("imdb_id"), on="imdb_id", how="left")

start = time.time()
statuses, failures = {}, []
for i, film in movies.iterrows():
    try:
        status = collect_film(film["imdb_id"], film["release_date"])["status"]
    except Exception as error:          # un film en échec n'arrête pas la collecte : on le note
        status = "error"
        failures.append((film["imdb_id"], repr(error)[:200]))
    statuses[status] = statuses.get(status, 0) + 1

    if (i + 1) % 50 == 0 or i + 1 == len(movies):
        minutes = (time.time() - start) / 60
        print(f"{i + 1} / {len(movies)} films | {minutes:.0f} min | {statuses}", flush=True)

print("\nTerminé. Films en échec :", len(failures))
for imdb_id, error in failures:
    print(" ", imdb_id, error)
