"""Contrôle des recettes de Kaggle avec Wikipédia (section 8 du notebook 01).

Pour chaque film qui a une page Wikipédia en anglais, le script lit le champ « gross »
de l'infobox (page d'aujourd'hui) et le convertit en dollars.
Il sert seulement à vérifier la cible : ces montants n'entrent dans aucun modèle.

Lancer depuis la racine du projet : python notebooks/check_revenue.py
Les pages déjà téléchargées sont gardées dans data/raw/ et relues.
"""

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

DATA_PATH = Path(__file__).resolve().parent.parent / "data"
PAGES_FILE = DATA_PATH / "raw" / "wiki_revenue_pages.json"
OUTPUT_FILE = DATA_PATH / "processed" / "revenue_wikipedia.csv"
API_URL = "https://en.wikipedia.org/w/api.php"


def download_pages(titles):
    """Début de chaque page (avec l'infobox), 50 titres par requête, avec une pause entre les requêtes."""
    session = requests.Session()
    session.headers["User-Agent"] = "student-data-check/1.0 (python-requests)"
    pages, new_titles = {}, {}
    for start in range(0, len(titles), 50):
        params = {"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main", "rvsection": 0,
                  "titles": "|".join(titles[start:start + 50]), "redirects": 1, "format": "json", "formatversion": 2, "maxlag": 5}
        for _ in range(6):   # serveur occupé : on attend puis on réessaie
            response = session.post(API_URL, data=params, timeout=60)
            if response.status_code == 200 and "error" not in response.json():
                break
            time.sleep(int(response.headers.get("Retry-After", 5)))
        else:
            raise RuntimeError(f"Wikipédia ne répond pas (titres {start} à {start + 50})")
        query = response.json()["query"]
        for change in query.get("normalized", []) + query.get("redirects", []):
            new_titles[change["from"]] = change["to"]   # page renommée depuis la collecte
        for page in query["pages"]:
            if "revisions" in page:
                pages[page["title"]] = page["revisions"][0]["slots"]["main"]["content"]
        time.sleep(1)
    return {"pages": pages, "map": new_titles}


def current_title(title, new_titles):
    """Suit les redirections (page renommée)."""
    for _ in range(4):
        title = new_titles.get(title, title)
    return title


def read_gross(wikitext):
    """Texte du champ « gross » et montant en dollars (le plus grand s'il y en a plusieurs)."""
    field = re.search(r"\|\s*gross\s*=(.*?)(?=\n\s*\|\s*[a-z_ ]+=|\n\}\})", wikitext, re.S | re.I)
    if not field:
        return None, None
    text = re.sub(r"<ref[^>/]*/>|<ref.*?</ref>|<!--.*?-->", "", field.group(1), flags=re.S)
    text = " ".join(re.sub(r"&nbsp;|\{\{nbsp\}\}|\xa0", " ", text).split()).replace("{{US$|", "$")
    if not text or re.search(r"\$\s*\d+,\d{1,2}\s*(?:million|billion)", text):   # « $5,1 million » : écriture ambiguë, laissée de côté
        return text or None, None
    amounts = []
    for amount in re.finditer(r"(?<![A-Z])(?:US)?\$\s*([\d.,]+)(?:\s*[–-]\s*\$?[\d.,]+)?\s*(million|billion)?", text):
        if re.search(r"[ACZ]$", text[max(0, amount.start() - 2):amount.start()]):
            continue   # dollars australiens, canadiens ou néo-zélandais
        try:
            value = float(amount.group(1).replace(",", "").rstrip("."))
        except ValueError:
            continue
        amounts.append(value * {"million": 1e6, "billion": 1e9}.get(amount.group(2), 1))
    return text, max(amounts, default=None)


if __name__ == "__main__":
    films = pd.read_csv(DATA_PATH / "processed" / "wiki_all.csv", usecols=["imdb_id", "wiki_title"]).dropna()
    if not PAGES_FILE.exists():
        PAGES_FILE.write_text(json.dumps(download_pages(sorted(set(films["wiki_title"])))), encoding="utf-8")
    saved = json.loads(PAGES_FILE.read_text(encoding="utf-8"))
    results = [read_gross(saved["pages"].get(current_title(title, saved["map"]), "")) for title in films["wiki_title"]]
    films["gross_text"] = [text for text, _ in results]
    films["wikipedia_revenue"] = [value for _, value in results]
    films.to_csv(OUTPUT_FILE, index=False)
    print("Films avec une page :", len(films), "| recettes en dollars lisibles :", films["wikipedia_revenue"].notna().sum())
