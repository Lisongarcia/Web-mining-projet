# Prédire les recettes d'un film grâce au Web Mining

Projet du cours **Web Mining (MLSMM2153)**, UCLouvain, groupe 5 : Lison Garcia Alvarez, Rahima Gnani, Alexandre Salebongo.

## La question

**Les informations publiées sur Wikipédia avant la sortie d'un film permettent-elles de mieux prédire ses recettes mondiales ?**

- **Cible** : `log_revenue` = log10 des recettes mondiales (`revenue`) du jeu de données [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) (Kaggle).
- **Point de comparaison** : une **baseline**, c'est-à-dire un modèle qui n'utilise que les variables du jeu de données (budget, genres, durée…).
- **Enrichissement par le web** : pour chaque film, la page Wikipédia en anglais **telle qu'elle était la veille de sa sortie**, jamais une version plus récente (sinon le modèle verrait le box-office et les critiques : fuite de données). On en tire :
  - le **texte** de la page → **Text Mining** (TF-IDF, Doc2Vec, BERT) ;
  - l'**activité** de la page dans les 30 jours avant la sortie (nombre de contributeurs) ;
  - les **liens** de l'infobox (acteurs, réalisateur, studio…) → **Link Analysis** (graphe films–personnes).
- **Comparaison équitable** : même algorithme, mêmes films, même découpage, même métrique. Seul le jeu de variables change.

## Résultats principaux

RMSE sur l'échelle log10 des recettes (plus bas = meilleur). Les choix sont faits sur la **validation croisée** (CV, train 2005-2014) ; le **test** (2015-2016) ne sert qu'à mesurer les modèles, jamais à les choisir.

| Modèle | Variables | CV RMSE | Test RMSE | Notebook |
|---|---|---|---|---|
| Naïf | moyenne du train | 1,262 | 1,257 | 02 |
| **M0 : baseline** | 39 variables du jeu de données | 0,874 | 0,832 | 02 |
| M1 | M0 + indicateurs (page avant la sortie, section résumé) | 0,864 | 0,839 | 04 |
| M2 | M1 + texte (TF-IDF de l'introduction) | 0,855 | 0,810 | 04 |
| M3 | M1 + activité (contributeurs dans les 30 jours avant la sortie) | 0,826 | 0,790 | 04b, 04 |
| **M5 : texte + activité** | M3 + TF-IDF de l'introduction | 0,822 | **0,768** | 04 |
| **M5 + graphe** | M5 + mesures du graphe biparti (degré, proximité, intermédiarité) = **modèle final** | **0,802** | à venir | 05, 06 |
| Modèle complémentaire | M5 + graphe par rôle, similarités, communautés, k-core, Katz (analyse complémentaire) | 0,792 | à venir | 05, 06 |

« À venir » : le test est relancé avec la version finale du graphe (notebook 06).

**En bref.**
- Le **budget** est de loin la variable la plus importante de la baseline (notebook 02).
- Sur le test, le modèle M5 fait **7,7 % d'erreur en moins** que la baseline (RMSE 0,768 contre 0,832), un gain établi par bootstrap. L'**activité** de la page apporte plus que son **texte**, mais le texte ajoute encore un peu (notebooks 04 et 06).
- En validation croisée, le **graphe** ajoute un gain établi à M5 (0,822 → 0,802), surtout grâce aux **studios** (notebook 05).

> **Modèle final** : M5 + graphe biparti, choisi sur la validation croisée. Son erreur y est **8,3 % plus basse** que celle de la baseline. C'est le modèle le plus simple qui passe la règle de choix du cours (notebook 05, section 5).

## Les notebooks, dans l'ordre

Chaque choix est expliqué et justifié dans les notebooks, dans le texte qui ouvre chaque section (et les cellules « Ce qu'on retient » du 01 et du 02).

| # | Notebook | Ce qu'il fait | Crée | Auteur·e |
|---|---|---|---|---|
| 01 | [`01_exploration.ipynb`](notebooks/01_exploration.ipynb) | Exploration et nettoyage du jeu de données, choix de la cible et des variables, fuites de données évitées, contrôle des recettes avec Wikipédia | `movies_clean.csv` | Lison |
| 02 | [`02_baseline.ipynb`](notebooks/02_baseline.ipynb) | Protocole d'évaluation et baseline, construite marche par marche (naïf → genres → budget → baseline) | `baseline_features.csv`, `scores_baseline.csv` | Lison |
| 03 | [`03_scraping.ipynb`](notebooks/03_scraping.ipynb) | Collecte des pages Wikipédia d'avant la sortie : test sur 50 films, puis les 3 449 films | `wiki_all.csv`, `wiki_all.json` | Lison |
| 04 | [`04_text_mining.ipynb`](notebooks/04_text_mining.ipynb) | Text Mining : corpus, prétraitement, TF-IDF, Doc2Vec, BERT ; choix du modèle M5 | `text_clean_prerelease.csv`, `text_mining_settings.json`, `scores_text_mining.csv` | Rahima |
| 04b | [`04b_wiki_activity.ipynb`](notebooks/04b_wiki_activity.ipynb) | Activité de la page avant la sortie (modifications et contributeurs humains, sans les robots) | `wiki_activity.csv` | Lison |
| 05 | [`05_link_analysis.ipynb`](notebooks/05_link_analysis.ipynb) | Link Analysis : graphe films–personnes, 3 mesures, variables sans fuite, choix du modèle final, analyses complémentaires (communautés, similarités, graphe par rôle, Katz), images Gephi | `graph_*.csv`, `graph_model_columns.json`, `scores_link_analysis_v2.csv`, `data/gephi/` | Rahima (images : Rahima et Lison) |
| 06 | [`06_test_final.ipynb`](notebooks/06_test_final.ipynb) | Test final sur 2015-2016 : modèles et comparaisons écrits avant le test, bootstrap apparié | `scores_test_final_v2.csv`, `test_final_comparisons_v2.csv` | Lison |

**Ordre entre 04 et 04b.** 04b collecte l'activité de la page, que 04 ajoute aux modèles (section 11). Comme ce fichier est dans le dossier de données sur OneDrive (voir [Reproduire les analyses](#reproduire-les-analyses)), **chaque notebook s'exécute seul**, dans n'importe quel ordre.

**Fichiers Python partagés** (dans `notebooks/`, importés par les notebooks) :
- `protocol.py` : le **protocole commun** (films, découpage, folds, modèle, grille de α, métriques), défini une seule fois pour tout le groupe ;
- `wiki_scraper.py` : les fonctions de collecte (Wikidata, API de Wikipédia, cache, robots) ;
- `collect_all.py` : le script qui a lancé la collecte complète (environ 5 heures) ;
- `check_revenue.py` : le script qui lit les recettes affichées par Wikipédia, pour contrôler la cible (notebook 01, section 8) ;
- `text_mining_tools.py` : Doc2Vec utilisable dans un Pipeline scikit-learn (écrit par le notebook 04).

## Le protocole commun (`notebooks/protocol.py`)

| Élément | Choix | Pourquoi |
|---|---|---|
| Films | 3 449 films sortis de 2005 à 2016 | Wikipédia contient rarement une page écrite avant la sortie pour les films plus anciens |
| Découpage | **chronologique** : train 2005-2014 (2 845 films), test 2015-2016 (604 films) | apprendre sur le passé pour prédire l'avenir, comme un studio avant la sortie |
| Validation | `TimeSeriesSplit`, 5 folds, dans le train | chaque fold valide sur une période plus récente que celle où il apprend |
| Modèle | Pipeline : médiane du train → standardisation → **régression Ridge** | même algorithme pour tous les modèles ; ce qui apprend est réappris à chaque fold |
| Réglage | α choisi par validation croisée dans une grille fixe (0,01 à 100 000) | aucun réglage sur le test |
| Métriques | **RMSE** (décide), MAE (contrôle), R² (présentation) | erreurs relatives, comparables d'un film à l'autre grâce au log |
| Règle de choix | un modèle passe si son gain de CV RMSE sur M0 dépasse l'écart-type de ses 5 scores ; à égalité, on garde le plus simple | règle du cours de Data Science, vérifiée par un bootstrap apparié (05, section 5) |

## Organisation du dépôt

```
├── README.md
├── requirements.txt         ← librairies Python (versions exactes)
├── .gitignore               ← fichiers exclus du dépôt
├── notebooks/               ← les analyses (01 à 06) et les fichiers Python partagés
└── data/                    ← PAS dans le dépôt : à télécharger sur OneDrive (voir ci-dessous)
    ├── raw/                 ← fichiers Kaggle et cache de la collecte Wikipédia
    ├── processed/           ← données préparées par les notebooks (dont le résultat de la collecte)
    └── gephi/               ← graphe exporté pour Gephi (CSV, GEXF) et images Gephi
```

Selon la consigne du cours, le dépôt ne contient **que du code** : ni données, ni pages web, ni images Gephi. Tout cela est sur OneDrive.

## Reproduire les analyses

### 1. Environnement Python

Le projet utilise **Python 3.12**. Depuis la racine du projet :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installe aussi le modèle anglais de spaCy (`en_core_web_sm`). Dans VS Code, choisir ensuite l'interpréteur `.venv` (`Cmd+Shift+P` → « Python: Select Interpreter »).

### 2. Données

**Chemin rapide (conseillé) : le dossier OneDrive.** La collecte Wikipédia prend environ 5 heures. Pour ne pas devoir la relancer, toutes nos données sont sur OneDrive :

**[Dossier de données sur OneDrive (UCLouvain)](https://uclouvain-my.sharepoint.com/:f:/g/personal/lison_garcia_student_uclouvain_be/IgCmJRwiQTnISq9QtnZF5EF8AeoXHbVEdPkkQUTEniaOahQ?e=HL5DWq)**

Le lien est réservé aux comptes UCLouvain : se connecter avec son identifiant UCLouvain avant de télécharger.

1. Télécharger `data_groupe5.zip`.
2. Le décompresser à la racine du projet. On obtient un dossier `data/` à côté de `notebooks/`.

Le zip contient les fichiers Kaggle utilisés (`data/raw/`), le cache de la collecte Wikipédia (`data/raw/wiki_cache/`), toutes les données préparées (`data/processed/`) et les fichiers Gephi (`data/gephi/`). Avec ce dossier, **tous les notebooks s'exécutent sans collecte**, car les notebooks 03 et 04b relisent le cache au lieu d'interroger Wikipédia. Le notebook 03 a seulement besoin d'une connexion Internet pour 3 petites requêtes : lire `robots.txt` et redemander les 2 versions de page masquées par Wikipédia (leur refus n'est pas gardé dans le cache).

**Chemin complet : tout recréer.** Sans OneDrive, on télécharge les fichiers Kaggle (ci-dessous), puis on lance les notebooks dans l'ordre. Le script `notebooks/collect_all.py` refait la collecte Wikipédia (environ 5 heures) et remplit le cache.

Les fichiers Kaggle se téléchargent avec l'API Kaggle, qui demande une clé personnelle :

1. Sur kaggle.com : *Settings* → *API Tokens* → **Generate New Token**, puis copier le token.
2. L'enregistrer dans un fichier privé, sans l'afficher (macOS) :

```bash
mkdir -p ~/.kaggle && pbpaste > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
```

⚠️ Ne jamais mettre ce token dans le projet ni le publier : c'est l'équivalent d'un mot de passe.

3. Télécharger les fichiers :

```bash
mkdir -p data/raw
for f in movies_metadata.csv credits.csv keywords.csv links.csv; do
    kaggle datasets download rounakbanik/the-movies-dataset -f "$f" -p data/raw --unzip
done
```

Les fichiers `ratings.csv` et `ratings_small.csv` ne sont volontairement **pas** téléchargés : ce sont des notes de spectateurs, données après la sortie des films (fuite de données).

### 3. Lancer les notebooks

Ouvrir les notebooks dans VS Code (extension Jupyter) ou avec `jupyter notebook`, puis « Run All ». Les notebooks sont enregistrés **avec leurs résultats** : on peut les lire sans les exécuter.

| Notebook | Durée d'exécution (environ) | Remarque |
|---|---|---|
| 01, 02 | quelques minutes | |
| 03 | quelques minutes | relit le cache de la collecte ; sans cache (`data/raw/wiki_cache/`), la collecte complète prend environ 5 heures |
| 04 | 10 à 45 minutes | Doc2Vec et BERT ; la première fois, les deux modèles BERT (environ 500 Mo) se téléchargent depuis Hugging Face, puis les vecteurs sont enregistrés et relus. |
| 04b | quelques minutes | relit le cache ; sans cache, la collecte prend environ 1 heure par fenêtre de temps |
| 05 | 30 minutes la première fois | les variables du graphe sont enregistrées dans `data/processed/` puis relues |
| 06 | quelques minutes | s'arrête volontairement à la section 4 tant que `RUN_FINAL_TEST = False` |

## Décisions méthodologiques importantes

Le détail est dans chaque notebook. Les plus importantes :

**Nettoyage (01).** 45 466 films au départ → 7 244 films avec des recettes connues et crédibles (≥ 1 000 $) → 7 148 sans les films de 2017 (recettes encore partielles) → **3 449 films de 2005 à 2016** pour l'analyse (02).

**Cible.** log10(`revenue`) : les recettes sont très asymétriques (moyenne 69 M$ contre médiane 17 M$), et le log mesure des erreurs relatives. Certaines recettes de Kaggle sont trop basses par rapport à Wikipédia, surtout pour les petits films (01, section 8). On garde Kaggle pour tous les films, car la conclusion est la même sans les films douteux (05, section 5.3).

**Fuites de données évitées.**
- Aucune variable mesurée après la sortie : `vote_average`, `vote_count`, `popularity`, fichiers `ratings`, mots-clés (`keywords.csv`).
- `belongs_to_collection` remplacée par `is_sequel` : un premier film n'entre dans une saga que s'il a eu du succès.
- Wikipédia : **la dernière version de chaque page avant la date de sortie** (03), jamais la page actuelle.
- Activité (04b) : seulement les 30 jours **avant** la sortie.
- Graphe (05) : pour un film sorti au mois T, seuls les films sortis **avant** T entrent dans le graphe.

**Collecte (03).** API de Wikipédia et de Wikidata, avec un User-Agent qui identifie le projet, une requête par seconde et un cache local, selon les règles *API:Etiquette* de Wikimedia. 81 % des films (2 790 sur 3 449) avaient une page avant leur sortie ; les autres sont gardés avec un texte vide et un indicateur.

**Text Mining (04).** TF-IDF, Doc2Vec et BERT (modèles gelés) comparés sur le même texte et dans le même Pipeline. Le TF-IDF de l'introduction est retenu sur la validation croisée.

**Link Analysis (05).** Graphe **biparti** films–personnes/sociétés, à partir des liens de l'infobox (rôles gardés : acteurs, réalisation, production, scénario, musique, image, montage, sociétés ; pays, langues et dates exclus). Trois mesures du cours (degré, closeness harmonique, intermédiarité) sont calculées pour chaque personne dans le graphe du passé, puis résumées par film (moyenne et maximum). PageRank n'est pas utilisé : il est fait pour un graphe orienté, et le nôtre ne l'est pas. Un graphe **par rôle** (graphe hétérogène, une couche par type de lien), les communautés, les similarités entre films et la centralité de Katz sont étudiés en **analyse complémentaire** : leur gain est trop petit pour remplacer le modèle final, plus simple.

## Sources et licences

- **The Movies Dataset** (Rounak Banik, Kaggle) : les fichiers bruts sont sur OneDrive, pas dans le dépôt ; `data/processed/movies_clean.csv` en est une version nettoyée.
- **Wikipédia en anglais** : les textes et les liens contenus dans `data/processed/wiki_*` (sur OneDrive) et les fichiers qui en dérivent sont sous licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Chaque page est identifiée par son numéro de version (`revid`) : `https://en.wikipedia.org/w/index.php?oldid=<revid>` affiche la version exacte utilisée et l'historique de ses auteurs.
- **Activité Wikipédia** : idée reprise de Mestyán, Yasseri et Kertész (2013), « Early Prediction of Movie Box Office Success Based on Wikipedia Activity Big Data », *PLOS ONE* 8(8), e71226.

## Travaux préparatoires

Avant de choisir une version finale, plusieurs membres du groupe ont exploré les mêmes étapes. Ces versions restent consultables sur leurs branches GitHub :

| Branche | Contenu | Auteur·e |
|---|---|---|
| [`text-mining`](https://github.com/Lisongarcia/Web-mining-projet/tree/text-mining) | première version du Text Mining (TF-IDF, Doc2Vec, BERT) | Lison |
| [`text-mining-alexandre`](https://github.com/Lisongarcia/Web-mining-projet/tree/text-mining-alexandre) | Text Mining avec bootstrap | Alexandre |
| [`link-analysis`](https://github.com/Lisongarcia/Web-mining-projet/tree/link-analysis) | première version de la Link Analysis (un graphe par année) et sa première image Gephi | Lison |
