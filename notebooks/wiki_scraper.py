"""
Collecte des pages Wikipedia telles qu'elles étaient AVANT la sortie de chaque film.

Ce fichier regroupe les fonctions de collecte utilisées par notebooks/03_scraping.ipynb.
Il suit les 4 étapes de la collecte du cours de Web Mining (partie 2) :

1. Identifier  : imdb_id → Wikidata (propriété P345 = identifiant IMDb) → titre de la page
                 Wikipedia en anglais. L'imdb_id est unique : pas de problème d'homonymes.
2. Télécharger : par l'API officielle de Wikipedia (MediaWiki Action API) :
                 - la dernière version de la page enregistrée AVANT la date de sortie ;
                 - le HTML de cette version.
                 Chaque réponse est gardée sur le disque (stockage intermédiaire, cours 2.3) :
                 on ne télécharge jamais deux fois la même chose.
3. Extraire    : avec BeautifulSoup, le texte par section (résumé, production…),
                 l'infobox et ses liens.
4. Stocker     : fait dans le notebook (CSV pour le tableau, JSON pour ce qui est imbriqué).

Règles de politesse suivies (page « API:Etiquette » de Wikimedia) :
- un User-Agent qui dit qui nous sommes, avec un contact (et pas celui d'un navigateur) ;
- une requête à la fois, avec une pause entre deux requêtes ;
- le paramètre maxlag : si les serveurs sont chargés, Wikipedia nous demande d'attendre ;
- un cache local.

Utilisation dans un notebook :  from wiki_scraper import collect_film
"""

import json
import time
from datetime import date, timedelta
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Réglages
# ---------------------------------------------------------------------------

# Qui nous sommes : demandé par Wikimedia pour pouvoir nous contacter en cas de problème
USER_AGENT = ("MLSMM2153-Group5-WebMining/1.0 "
              "(UCLouvain student project; lison.garcia@student.uclouvain.be) "
              f"python-requests/{requests.__version__}")

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"

# Dossier du cache : une réponse de l'API = un fichier JSON (data/raw/ n'est pas publié sur GitHub)
CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "wiki_cache"

PAUSE_SECONDS = 1.0   # pause entre deux requêtes réellement envoyées
MAX_TRIES = 5         # nombre d'essais si Wikipedia demande d'attendre

# Mots qui signalent la section du résumé du film (« Plot », « Plot synopsis », « Premise »…)
PLOT_WORDS = {"plot", "synopsis", "premise", "summary", "story", "storyline"}
# Mots qui signalent une section sur la fabrication du film
PRODUCTION_WORDS = ("production", "development", "filming", "casting")
# Sections de fin de page : des listes de sources et de liens, pas du texte sur le film
END_SECTIONS = {"references", "external links", "see also", "further reading", "bibliography", "notes", "sources"}

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT


# ---------------------------------------------------------------------------
# Étape 2 : télécharger (avec cache et politesse)
# ---------------------------------------------------------------------------

def cached_get(cache_name, url, params):
    """Renvoie la réponse JSON de l'API, depuis le cache si on l'a déjà, sinon depuis Wikipedia."""
    cache_file = CACHE_PATH / f"{cache_name}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    params = {**params, "format": "json", "formatversion": 2, "maxlag": 5}
    for attempt in range(MAX_TRIES):
        time.sleep(PAUSE_SECONDS)
        response = session.get(url, params=params, timeout=30)
        # 429 = trop de requêtes ; 503 ou erreur « maxlag » = serveurs chargés : on attend et on réessaie
        busy = response.status_code in (429, 503)
        if response.status_code == 200:
            data = response.json()
            busy = data.get("error", {}).get("code") == "maxlag"
            if not busy:
                if "error" in data:
                    raise RuntimeError(f"Erreur de l'API pour {cache_name} : {data['error']}")
                CACHE_PATH.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                return data
        if not busy:
            response.raise_for_status()
        wait = int(response.headers.get("Retry-After", 5)) * (attempt + 1)
        print(f"  Wikipedia demande d'attendre : pause de {wait} s ({cache_name})")
        time.sleep(wait)
    raise RuntimeError(f"Abandon après {MAX_TRIES} essais : {cache_name}")


# ---------------------------------------------------------------------------
# Étape 1 : identifier la page (imdb_id → Wikidata → Wikipedia en anglais)
# ---------------------------------------------------------------------------

def find_enwiki_title(imdb_id):
    """Renvoie (liste des entités Wikidata trouvées, titre de la page Wikipedia en anglais ou None)."""
    search = cached_get(f"wikidata_search_{imdb_id}", WIKIDATA_API, {
        "action": "query", "list": "search", "srsearch": f"haswbstatement:P345={imdb_id}"})
    qids = [hit["title"] for hit in search["query"]["search"]]
    if not qids:
        return [], None

    entities = cached_get(f"wikidata_sitelinks_{imdb_id}", WIKIDATA_API, {
        "action": "wbgetentities", "ids": "|".join(qids), "props": "sitelinks", "sitefilter": "enwiki"})
    # Plusieurs entités pour un même imdb_id (rare) : on garde la première qui a une page en anglais
    for qid in qids:
        enwiki = entities["entities"][qid].get("sitelinks", {}).get("enwiki")
        if enwiki:
            return qids, enwiki["title"]
    return qids, None


def last_revision_before(title, imdb_id, release_date):
    """Renvoie la dernière version de la page enregistrée avant le jour de sortie (ou None)."""
    data = cached_get(f"revision_{imdb_id}", WIKIPEDIA_API, {
        "action": "query", "prop": "revisions", "titles": title,
        "rvlimit": 1, "rvdir": "older",                 # en remontant le temps…
        "rvstart": f"{release_date}T00:00:00Z",         # … à partir de minuit le jour de sortie
        "rvprop": "ids|timestamp|size"})
    revisions = data["query"]["pages"][0].get("revisions", [])
    return revisions[0] if revisions else None


def revision_html(revid):
    """Renvoie le HTML d'une version précise de la page (identifiée par son numéro, revid)."""
    data = cached_get(f"parse_{revid}", WIKIPEDIA_API, {
        "action": "parse", "oldid": revid, "prop": "text",
        "disableeditsection": 1, "disablelimitreport": 1})
    return data["parse"]["text"]


# ---------------------------------------------------------------------------
# Étape 3 : extraire (BeautifulSoup)
# ---------------------------------------------------------------------------

def clean_soup(html):
    """Lit le HTML et retire le bruit : appels de notes [1], sommaire, styles, bandeaux."""
    soup = BeautifulSoup(html, "html.parser")
    for noise in soup.select("sup.reference, style, script, #toc, .toc, .navbox, .mw-editsection, .reflist"):
        noise.decompose()
    return soup


def split_sections(soup):
    """Découpe la page en sections : {nom de la section (h2) : texte}. L'introduction s'appelle 'lead'."""
    root = soup.select_one("div.mw-parser-output") or soup
    sections, current = {"lead": []}, "lead"
    for element in root.find_all(recursive=False):
        # Un titre de niveau 2 ouvre une nouvelle section (selon la version, <h2> seul ou dans un <div>)
        heading = element if element.name == "h2" else element.find("h2") if "mw-heading2" in element.get("class", []) else None
        if heading is not None:
            current = heading.get_text(" ", strip=True)
            sections.setdefault(current, [])
            continue
        if element.name == "table":          # infobox et tableaux : pas du texte suivi
            continue
        # On garde les paragraphes et les listes (les sous-sections h3 restent dans leur section h2)
        blocks = [element] if element.name in ("p", "ul", "ol") else element.find_all(["p", "ul", "ol"])
        for block in blocks:
            text = block.get_text(" ", strip=True)
            if text:
                sections[current].append(text)
    return {name: " ".join(parts) for name, parts in sections.items()}


def read_infobox(soup):
    """Renvoie (champs de l'infobox {libellé : valeur}, liens de l'infobox [(libellé, page liée)])."""
    infobox = soup.select_one("table.infobox")
    fields, links = {}, []
    if infobox is None:
        return fields, links
    for row in infobox.select("tr"):
        label, value = row.find("th"), row.find("td")
        if label is None or value is None:
            continue
        label_text = label.get_text(" ", strip=True)
        if "box office" in label_text.lower():          # recettes : jamais (fuite de données)
            continue
        fields[label_text] = value.get_text(" ", strip=True)
        for a in value.select('a[href^="/wiki/"]'):
            target = a["href"].removeprefix("/wiki/").split("#")[0]
            # On ignore les pages spéciales (Template:, File:…) et les liens rouges (page inexistante)
            if ":" not in target and "new" not in a.get("class", []):
                links.append((label_text, target))
    return fields, links


def is_redirect(soup):
    """Vrai si la version n'est qu'une redirection (ex. vers la page du réalisateur)."""
    return soup.select_one(".redirectMsg, .redirectText") is not None


# ---------------------------------------------------------------------------
# Tout ensemble, pour un film
# ---------------------------------------------------------------------------

def count_words(text):
    return len(text.split()) if text else 0


def collect_film(imdb_id, release_date):
    """Collecte un film et renvoie un dictionnaire (une ligne du futur tableau).

    status vaut :
      'no_wikidata'          : aucun élément Wikidata avec cet identifiant IMDb
      'no_enwiki'            : élément Wikidata trouvé, mais pas de page Wikipedia en anglais
      'created_after_release': la page existe, mais a été créée après la sortie
      'redirect_before'      : avant la sortie, la page n'était qu'une redirection
      'revision_hidden'      : la version d'avant la sortie a été masquée par Wikipedia (illisible)
      'ok'                   : une vraie page existait avant la sortie
    """
    row = {"imdb_id": imdb_id, "release_date": release_date, "status": None,
           "n_wikidata": 0, "wiki_title": None, "revid": None, "revision_time": None,
           "sections": [], "lead_text": "", "plot_section": None, "plot_text": "",
           "production_text": "", "page_words": 0, "infobox": {}, "infobox_links": []}

    qids, title = find_enwiki_title(imdb_id)
    row["n_wikidata"], row["wiki_title"] = len(qids), title
    if not qids:
        row["status"] = "no_wikidata"
        return row
    if title is None:
        row["status"] = "no_enwiki"
        return row

    revision = last_revision_before(title, imdb_id, release_date)
    if revision is None:
        row["status"] = "created_after_release"
        return row
    row["revid"], row["revision_time"] = revision["revid"], revision["timestamp"]

    try:
        html = revision_html(revision["revid"])
    except RuntimeError as error:
        # Révision masquée par les administrateurs de Wikipedia : personne ne peut la lire.
        # Choix du groupe (2 films sur 3 449) : on compte ce film comme « sans page ».
        if "permissiondenied" not in str(error):
            raise
        row["status"] = "revision_hidden"
        return row
    soup = clean_soup(html)
    if is_redirect(soup):
        row["status"] = "redirect_before"
        return row

    sections = split_sections(soup)
    row["status"] = "ok"
    row["sections"] = [name for name in sections if name != "lead"]
    row["lead_text"] = sections["lead"]
    plot_names = [name for name in sections if PLOT_WORDS & set(name.lower().split())]
    if plot_names:
        row["plot_section"], row["plot_text"] = plot_names[0], sections[plot_names[0]]
    row["production_text"] = " ".join(text for name, text in sections.items()
                                      if any(word in name.lower() for word in PRODUCTION_WORDS))
    row["page_words"] = sum(count_words(text) for name, text in sections.items()
                            if name.lower() not in END_SECTIONS)
    row["infobox"], row["infobox_links"] = read_infobox(soup)
    return row


# ---------------------------------------------------------------------------
# Activité de la page avant la sortie (idée de Mestyán, Yasseri et Kertész, PLOS ONE, 2013)
# ---------------------------------------------------------------------------

def official_bots():
    """Les comptes qui ont aujourd'hui le statut officiel de robot sur Wikipedia (groupe « bot »)."""
    bots, more, page = set(), {}, 0
    while True:
        data = cached_get(f"botgroup_{page}", WIKIPEDIA_API, {
            "action": "query", "list": "allusers", "augroup": "bot", "aulimit": "max", **more})
        bots |= {account["name"] for account in data["query"]["allusers"]}
        if "continue" not in data:
            return bots
        more, page = data["continue"], page + 1


def is_bot(user, official=frozenset()):
    """Un compte est un robot si son nom se termine par « bot » (SmackBot, Xqbot… : attrape aussi les
    anciens robots qui ont perdu leur statut) OU s'il a le statut officiel (ClueBot NG, CommonsDelinker…)."""
    return user.lower().endswith("bot") or user in official


def edits_before_release(title, imdb_id, release_date, days=30):
    """Renvoie les modifications de la page faites pendant les `days` jours avant le jour de sortie.

    Chaque modification est un dictionnaire {"timestamp": …, "user": …} (le nom peut manquer s'il a
    été masqué). Une réponse de l'API contient au plus 500 modifications : au-delà, on demande la suite.
    """
    end = (date.fromisoformat(release_date) - timedelta(days=days)).isoformat()
    revisions, more, page = [], {}, 0
    while True:
        data = cached_get(f"edits{days}_{imdb_id}_{page}", WIKIPEDIA_API, {
            "action": "query", "prop": "revisions", "titles": title,
            "rvlimit": "max", "rvdir": "older",            # en remontant le temps…
            "rvstart": f"{release_date}T00:00:00Z",         # … à partir de minuit le jour de sortie
            "rvend": f"{end}T00:00:00Z",                    # … jusqu'à `days` jours avant
            "rvprop": "timestamp|user", **more})
        revisions += data["query"]["pages"][0].get("revisions", [])
        if "continue" not in data:
            return revisions
        more, page = data["continue"], page + 1
