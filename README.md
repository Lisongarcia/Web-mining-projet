# Prédire les recettes d'un film grâce au Web Mining

Projet du cours **Web Mining (MLSMM2153)**, UCLouvain, groupe 5 : Lison Garcia Alvarez, Rahima Gnani, Alexandre Salebongo.

## La question

**Les informations publiées sur Wikipédia avant la sortie d'un film aident-elles à prédire ses recettes mondiales ?**

1. **Point de départ** : un modèle qui utilise seulement les données de Kaggle ([The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)) : budget, genres, durée… C'est la **baseline**, notée **M0**.
2. **Ajout du web** : pour chaque film, on prend sa page Wikipédia en anglais **telle qu'elle était avant sa sortie**. Une page plus récente contiendrait déjà le box-office : ce serait une **fuite de données**. On en tire trois informations :
   - le **texte** de la page (Text Mining) ;
   - son **activité**, c'est-à-dire le nombre de personnes qui l'ont modifiée dans les 30 jours avant la sortie ;
   - les **liens** vers les acteurs, le réalisateur, les studios… (Link Analysis).
3. **Comparaison** : même algorithme, mêmes films, même métrique. Seules les variables changent.

## Résultats principaux

Le score est le **RMSE**, l'erreur moyenne du modèle sur le logarithme des recettes : **plus bas = mieux**.
- **CV RMSE** : l'erreur en **validation croisée**, sur les films de 2005 à 2014. C'est elle qui sert à choisir.
- **Test RMSE** : l'erreur sur les films de 2015-2016. Elle sert à mesurer, jamais à choisir.

| Modèle | Variables | CV RMSE | Test RMSE | Notebook |
|---|---|---|---|---|
| Naïf | prédit toujours la moyenne | 1,262 | 1,257 | 02 |
| **M0 : baseline** | 39 variables de Kaggle | 0,874 | 0,832 | 02 |
| M1 | M0 + le film a une page, la page a un résumé | 0,864 | 0,838 | 04 |
| M2 | M1 + texte de l'introduction | 0,855 | 0,810 | 04 |
| M3 | M1 + activité de la page | 0,826 | 0,790 | 04 |
| M5 | M3 + texte de l'introduction | 0,822 | 0,767 | 04 |
| **M5 + graphe** | M5 + place du film dans le réseau = **modèle final** | **0,802** | **0,760** | 05 |
| Modèle complémentaire | M5 + graphe plus détaillé (analyse en plus) | 0,792 | 0,776 | 05 |

**En bref**
- Le modèle final fait **8,3 % d'erreur en moins** que la baseline en validation croisée, et **8,7 % en moins** sur le test.
- Le **budget** est la variable la plus importante de la baseline.
- L'**activité** de la page aide plus que son **texte**.
- Le **graphe** ajoute un gain en validation croisée, surtout grâce aux **studios**. Sur le test, ce gain n'est établi que pour la MAE, pas pour le RMSE (06, section 4.2).

**Pourquoi M5 + graphe ?** Selon la règle du cours de Data Science, un modèle est retenu si son gain sur M0 dépasse la variation de son erreur d'une période à l'autre (son écart-type). À égalité, on garde le plus simple. M5 + graphe est le modèle le plus simple qui passe cette règle, de peu (05, section 5).

## Les notebooks, dans l'ordre

| # | Notebook | Ce qu'il fait | Crée | Auteur·e |
|---|---|---|---|---|
| 01 | [`01_exploration.ipynb`](notebooks/01_exploration.ipynb) | Nettoyage des données, choix de la cible et des variables | `movies_clean.csv` | Lison |
| 02 | [`02_baseline.ipynb`](notebooks/02_baseline.ipynb) | Baseline, construite étape par étape | `baseline_features.csv`, `scores_baseline.csv` | Lison |
| 03 | [`03_scraping.ipynb`](notebooks/03_scraping.ipynb) | Collecte des pages Wikipédia d'avant la sortie | `wiki_all.csv`, `wiki_all.json` | Lison |
| 04 | [`04_text_mining.ipynb`](notebooks/04_text_mining.ipynb) | Text Mining : TF-IDF, Doc2Vec et BERT | `text_clean_prerelease.csv`, `text_mining_settings.json`, `scores_text_mining.csv` | Rahima |
| 04b | [`04b_wiki_activity.ipynb`](notebooks/04b_wiki_activity.ipynb) | Activité de la page avant la sortie (utilisée dans le 04) | `wiki_activity.csv` | Lison |
| 05 | [`05_link_analysis.ipynb`](notebooks/05_link_analysis.ipynb) | Link Analysis : graphe, mesures, choix du modèle final, images Gephi | `graph_*.csv`, `graph_model_columns.json`, `scores_link_analysis_v2.csv`, `data/gephi/` | Rahima (images : Rahima et Lison) |
| 06 | [`06_test_final.ipynb`](notebooks/06_test_final.ipynb) | Test final sur les films de 2015-2016 | `scores_test_final_v2.csv`, `test_final_comparisons_v2.csv` | Lison |

Avec le dossier de données OneDrive (voir [Reproduire les analyses](#reproduire-les-analyses)), chaque notebook s'exécute seul, dans n'importe quel ordre.

**Fichiers Python partagés** (dans `notebooks/`) :
- `protocol.py` : le protocole commun, écrit une seule fois pour tout le groupe ;
- `wiki_scraper.py` et `collect_all.py` : la collecte Wikipédia (environ 5 heures) ;
- `check_revenue.py` : le contrôle des recettes de Kaggle avec Wikipédia (01, section 8) ;
- `text_mining_tools.py` : l'outil Doc2Vec (écrit par le notebook 04).

## Le protocole commun (`notebooks/protocol.py`)

| Élément | Choix | Pourquoi |
|---|---|---|
| Cible | logarithme (base 10) des recettes mondiales | les recettes sont très inégales, le log compare des écarts relatifs |
| Films | 3 449 films de 2005 à 2016 | avant 2005, peu de films ont une page écrite avant leur sortie |
| Découpage | par date : train 2005-2014 (2 845 films), test 2015-2016 (604 films) | apprendre sur le passé pour prédire l'avenir |
| Validation croisée | 5 essais (**folds**) dans le train, chacun vérifié sur la période suivante | choisir sans toucher au test |
| Modèle | **régression Ridge** (régression linéaire qui limite ses coefficients) | reste stable avec beaucoup de variables, et le même pour tous |
| Réglage | α, la force de cette limite, choisi par validation croisée | aucun réglage sur le test |
| Métriques | le **RMSE décide**, la MAE contrôle, le R² sert à présenter | une seule métrique pour décider |
| Règle de choix | gain de CV RMSE sur M0 plus grand que l'écart-type du modèle ; à égalité, le plus simple | règle du cours, vérifiée par un bootstrap (tirages au sort de films) |

## Organisation du dépôt

```
├── README.md
├── requirements.txt         ← librairies Python (versions exactes)
├── .gitignore               ← fichiers exclus du dépôt
├── notebooks/               ← les analyses (01 à 06) et les fichiers Python partagés
└── data/                    ← PAS dans le dépôt : à télécharger sur OneDrive (voir ci-dessous)
    ├── raw/                 ← fichiers Kaggle et cache de la collecte Wikipédia
    ├── processed/           ← données préparées par les notebooks
    └── gephi/               ← graphe exporté pour Gephi et images
```

Selon la consigne du cours, le dépôt ne contient que du code. Les données et les images sont sur OneDrive.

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

Le zip contient les fichiers Kaggle utilisés (`data/raw/`), le cache de la collecte Wikipédia (`data/raw/wiki_cache/`), toutes les données préparées (`data/processed/`) et les fichiers Gephi (`data/gephi/`). Avec ce dossier, **tous les notebooks s'exécutent sans refaire la collecte**. Seul le notebook 03 a besoin d'Internet, pour 3 petites requêtes.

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

## Nos principaux choix

Le détail est dans chaque notebook.

**Films gardés (01, 02).** 45 466 au départ → 7 244 avec des recettes crédibles (au moins 1 000 $) → 7 148 sans 2017, année incomplète → **3 449** de 2005 à 2016.

**Pas de fuite de données.** On écarte ce qui n'était pas connu avant la sortie :
- les notes, les votes et la popularité ne sont pas utilisés ;
- on prend la dernière version de chaque page Wikipédia **avant** la date de sortie ;
- pour chaque film, le graphe est construit seulement avec les films sortis **avant son mois**.

**Collecte (03).** Elle passe par l'API de Wikipédia, au rythme d'une requête par seconde. 81 % des films ont une page avant leur sortie. Les autres sont gardés, avec un texte vide.

**Text Mining (04).** On garde le **TF-IDF** (un poids par mot) de l'introduction.
- BERT (version MPNet) a un meilleur score, mais il est écarté : il a été entraîné après la sortie de nos films et a pu lire des textes sur leur succès.
- Doc2Vec est à égalité avec le TF-IDF. On choisit le TF-IDF pour son erreur un peu plus basse et ses mots faciles à interpréter.

**Link Analysis (05).** Le graphe relie chaque film aux personnes et sociétés de sa page. Il est **biparti** : un lien va toujours d'un film à une personne ou une société.
- Trois mesures : le degré (nombre de films passés), la closeness harmonique (proximité avec le réseau) et l'intermédiarité (rôle de pont, à partir des plus courts chemins).
- PageRank n'est pas utilisé, car il est fait pour des liens orientés et les nôtres ne le sont pas. La centralité de Katz est testée à la place.
- Communautés, similarités, graphe par rôle et Katz sont des analyses complémentaires : leur gain est trop petit pour remplacer un modèle plus simple.

**Limites**
- Le modèle final passe la règle de choix de peu.
- Certaines recettes de Kaggle sont trop basses, surtout pour les petits films (01, section 8). Le gain reste d'environ 8 % sans les films douteux (05, section 5.3).
- Les films récents ont plus souvent une page Wikipédia que les anciens.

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
