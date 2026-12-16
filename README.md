# Prédire les recettes d'un film grâce au Web Mining

Projet du cours **Web Mining (MLSMM2153)**, groupe 5 : Lison Garcia Alvarez, Rahima Gnani, Alexandre Salebongo.

## La question

Peut-on mieux prédire les **recettes mondiales d'un film** (`revenue`) en exploitant de l'information disponible en ligne ?

Démarche en trois étapes :
1. **Baseline** : un modèle de régression entraîné uniquement sur les variables du jeu de données. C'est la performance à battre.
2. **Enrichissement** : collecte d'informations sur les films sur le web, transformées en variables par **Text Mining** et **Link Analysis**.
3. **Comparaison** : même algorithme, même découpage des données, même métrique ; seul le jeu de variables change.

Jeu de données : [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) (Rounak Banik, Kaggle).

Données web : les pages **Wikipedia en anglais** de chaque film, dans la dernière version enregistrée **avant sa date de sortie** (API MediaWiki, identification par `imdb_id` via Wikidata).

### Sources et licences

- The Movies Dataset (Kaggle) : les fichiers bruts se téléchargent avec l'API Kaggle (voir plus bas) et ne sont pas dans le dépôt ; `data/processed/movies_clean.csv` en est une version nettoyée.
- Les textes et les liens des pages Wikipedia contenus dans `data/processed/wiki_*` proviennent de [Wikipedia en anglais](https://en.wikipedia.org/), sous licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Chaque page est identifiée par son numéro de version (`revid`) : `https://en.wikipedia.org/w/index.php?oldid=<revid>` affiche la version exacte utilisée et l'historique de ses auteurs.

## Reproduire les analyses

### 1. Environnement Python

Le projet utilise **Python 3.12**. Depuis la racine du projet :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dans VS Code, choisir ensuite l'interpréteur `.venv` (`Cmd+Shift+P` → « Python: Select Interpreter »).

### 2. Clé d'API Kaggle

Les données se téléchargent avec l'API Kaggle, qui demande une clé personnelle :

1. Sur kaggle.com : *Settings* → *API Tokens* → **Generate New Token**, puis copier le token.
2. L'enregistrer dans un fichier privé, sans l'afficher (macOS) :

```bash
mkdir -p ~/.kaggle && pbpaste > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
```

⚠️ Ne jamais mettre ce token dans le projet ni le publier : c'est l'équivalent d'un mot de passe.

### 3. Téléchargement des données

```bash
mkdir -p data/raw
for f in movies_metadata.csv credits.csv keywords.csv links.csv links_small.csv; do
    kaggle datasets download rounakbanik/the-movies-dataset -f "$f" -p data/raw --unzip
done
```

Les fichiers `ratings.csv` et `ratings_small.csv` ne sont volontairement **pas** téléchargés : ce sont des notes de spectateurs, postérieures à la sortie des films (fuite de données, voir plus bas).

Les données brutes de `data/raw/` ne sont jamais modifiées : tout nettoyage se fait dans le code.

### 4. Lancer les notebooks

Ouvrir les notebooks dans VS Code (extension Jupyter) ou avec `jupyter notebook`, puis les exécuter **dans l'ordre**, de haut en bas (« Run All »).

Les données préparées (`data/processed/`) sont **fournies dans le dépôt**, en particulier le résultat de la collecte Wikipedia (`wiki_all.csv` et `wiki_all.json`), qui demande environ 5 heures de requêtes. Il n'est donc pas nécessaire de refaire la collecte pour exécuter les analyses, et les notebooks sont enregistrés avec leurs résultats.

| Notebook | Contenu |
|---|---|
| `notebooks/01_exploration.ipynb` | Exploration et nettoyage des données, choix de la métrique et des variables de la baseline. Crée `data/processed/movies_clean.csv` (7 148 films), point de départ des notebooks suivants |

## Organisation du dépôt

```
├── README.md
├── requirements.txt       ← librairies Python (versions exactes)
├── .gitignore             ← fichiers exclus du dépôt
├── data/raw/              ← données Kaggle (non versionnées, à télécharger)
├── data/processed/        ← données préparées par les notebooks (versionnées, dont la collecte Wikipedia)
└── notebooks/             ← analyses, dans l'ordre de leur numéro
```

## Décisions méthodologiques

Le détail et la justification de chaque décision se trouvent dans les cellules **« POINT DES DÉCISIONS »** du notebook `01_exploration.ipynb`. En résumé :

### Nettoyage des films

| Étape | Films restants |
|---|---|
| Fichier de départ | 45 466 |
| Retrait de 3 lignes mal formées et de 30 doublons (même identifiant) | 45 433 |
| Retrait des recettes inconnues (`revenue = 0`, qui signifie « non renseigné ») | 7 398 |
| Retrait des recettes erronées (< 1 000 $, ex. *The Sentinel*, 1977, 3 $) | 7 244 |
| Retrait des films de 2017 (recettes encore partielles au moment de la collecte) | **7 148** |

### Cible et évaluation

- **Cible** : log10(`revenue`). Les recettes sont très asymétriques (moyenne 69 M$ contre médiane 17 M$), et le log mesure des erreurs relatives, comparables d'un film à l'autre.
- **Métriques**, calculées sur le jeu de test :
  - **RMSE** : métrique principale, celle qui décide ;
  - **MAE** : contrôle de robustesse, moins sensible aux grosses erreurs ;
  - **R²** : pour présenter le gain par rapport à un modèle qui prédirait toujours la moyenne.
- **Trois niveaux de modèles** : modèle naïf (moyenne ou médiane du jeu d'entraînement) → baseline → modèle enrichi.

### Variables de la baseline (provisoire)

log(budget) et `budget_missing`, année, mois de sortie, durée, genres (une colonne par genre), `is_english`, `is_sequel`, `n_companies`.

- Budget et durée inconnus (0 ou valeur aberrante) : remplacés par la **médiane calculée sur le jeu d'entraînement uniquement**, avec une variable indiquant que la valeur manquait.
- Clé de jointure avec le web : `imdb_id` (toujours rempli et unique pour les 7 148 films).

### Fuites de données évitées

Aucune information postérieure à la sortie du film n'est utilisée :
- `vote_average`, `vote_count`, `popularity` et les fichiers `ratings` : mesurés après la sortie ;
- `belongs_to_collection` : remplacée par `is_sequel`, car un premier film n'entre dans une saga que s'il a eu du succès (les premiers films de sagas rapportent 5 fois plus que les films hors saga) ;
- les mots-clés (`keywords.csv`), dont certains décrivent la réception du film (« cult film », « oscar award ») ;
- le nombre d'acteurs et de membres d'équipe listés, qui reflète la complétude de la fiche TMDb, donc la popularité du film.

## Avancement

- [x] Exploration et nettoyage des données
- [ ] Baseline
- [ ] Collecte web (scraping)
- [ ] Text Mining (TF-IDF, Doc2Vec, BERT)
- [ ] Link Analysis
- [ ] Modèle enrichi et comparaison
