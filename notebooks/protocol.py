"""Protocole d'évaluation commun à tous les notebooks du projet.

Projet Web Mining (MLSMM2153) – Groupe 5.

Pourquoi un fichier commun ?
L'énoncé impose une comparaison « toutes choses égales par ailleurs » : même
films, même découpage, même algorithme, même réglage des hyperparamètres et
même métrique. Seul le jeu de variables change. Ces règles sont donc écrites
UNE seule fois ici, et chaque notebook les importe :

    from protocol import load_movies, split_train_test, tune_and_fit, evaluate

Ainsi, aucun notebook ne peut utiliser par erreur un autre découpage ou une
autre validation croisée.

Le protocole en bref :
1. Films sortis de 2005 à 2016 (3 449 films), triés par date.
2. Découpage chronologique : train = 2005-2014 (2 845 films, 82,5 %),
   test = 2015-2016 (604 films, 17,5 %). Le test ne sert qu'une fois, à la fin.
3. Modèle : Pipeline (imputation par la médiane du train, standardisation, Ridge).
4. α choisi par validation croisée chronologique à 5 folds, dans le train.
5. Métriques sur le test : RMSE (décide), MAE (contrôle), R² (présentation).
"""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constantes du protocole (à ne modifier que d'un commun accord dans le groupe)
# ---------------------------------------------------------------------------

# Dossier des données préparées par 01_exploration.ipynb. Le chemin est calculé
# à partir de l'emplacement de ce fichier : il fonctionne quel que soit le
# dossier depuis lequel on lance le notebook.
PROCESSED_PATH = Path(__file__).resolve().parent.parent / "data" / "processed"

# Période étudiée. Avant 2005, peu de films avaient une page Wikipedia écrite
# avant leur sortie ; or nous n'utilisons que la version de la page antérieure
# à la sortie, pour éviter la fuite de données (une page actuelle a été enrichie
# après la sortie, d'autant plus que le film a eu du succès).
# 2017 est déjà exclue dans 01_exploration (recettes encore partielles).
FIRST_YEAR = 2005
LAST_YEAR = 2016

# Dernière année du train : train = 2005-2014, test = 2015-2016.
# Années entières (règle simple à expliquer) et découpage le plus proche de
# 80/20 (82,5 / 17,5) ; train et test ont la même moyenne de log_revenue.
LAST_TRAIN_YEAR = 2014

# Valeurs de α candidates pour la Ridge, de très faible à très forte pénalité
# (×10 à chaque pas). Ce n'est PAS le α retenu : la validation croisée choisit
# parmi ces valeurs, séparément pour chaque modèle. La grille, elle, est la même
# pour tous les modèles (« même réglage des hyperparamètres »).
# Elle monte jusqu'à 100 000 car les modèles enrichis (TF-IDF, BERT) auront des
# centaines ou des milliers de variables et peuvent avoir besoin d'une pénalité
# plus forte. Elle est fixée AVANT d'avoir vu le moindre résultat. Si un modèle
# retient quand même la plus grande valeur, le vrai optimum est peut-être
# au-delà : à signaler.
ALPHA_VALUES = [0.01, 0.1, 1, 10, 100, 1000, 10_000, 100_000]

# Nombre de folds de la validation croisée chronologique
N_FOLDS = 5


# ---------------------------------------------------------------------------
# 1. Les films
# ---------------------------------------------------------------------------

def load_movies():
    """Charge les films de 2005 à 2016, triés par date de sortie.

    Le tri (année, puis mois, puis identifiant TMDb pour départager les films
    d'un même mois) est indispensable : la validation croisée chronologique
    découpe les données dans l'ordre des lignes. Le tri est le même chez tout
    le monde, sans aucun tirage au hasard.
    """
    movies = pd.read_csv(PROCESSED_PATH / "movies_clean.csv")

    # Filtre sur la période étudiée (bornes incluses)
    movies = movies[movies["year"].between(FIRST_YEAR, LAST_YEAR)]

    # Tri par date ; reset_index renumérote les lignes de 0 à 3 448 dans ce nouvel ordre
    movies = movies.sort_values(["year", "month", "id"]).reset_index(drop=True)
    return movies


# ---------------------------------------------------------------------------
# 2. Le découpage train / test
# ---------------------------------------------------------------------------

def split_train_test(X, y, years):
    """Découpage chronologique : train = films sortis jusqu'en 2014, test = 2015-2016.

    C'est le « hold-out » du cours de Data Science, mais la frontière se fait par
    date plutôt qu'au hasard : on apprend sur le passé et on prédit l'avenir,
    comme un studio avant la sortie. Un tirage au hasard permettrait d'apprendre
    sur des films de 2015 pour prédire un film de 2010 (fuite de données).

    Paramètres : X (variables), y (cible) et years (année de sortie de chaque
    film), dans le même ordre de lignes, celui de load_movies().
    Renvoie X_train, X_test, y_train, y_test (même ordre que train_test_split
    de scikit-learn).
    """
    # Sécurité : les films doivent être triés par date (voir load_movies)
    if not years.is_monotonic_increasing:
        raise ValueError("Les films doivent être triés par date : utiliser load_movies().")

    in_train = years <= LAST_TRAIN_YEAR   # True pour les films du train
    return X[in_train], X[~in_train], y[in_train], y[~in_train]


# ---------------------------------------------------------------------------
# 3. Le modèle et le réglage de α
# ---------------------------------------------------------------------------

def make_model():
    """Pipeline : imputation par la médiane → standardisation → Ridge.

    - SimpleImputer : remplace les valeurs manquantes (budget, durée…) par la
      médiane, calculée uniquement sur les données d'entraînement ;
    - StandardScaler : ramène chaque variable à une moyenne de 0 et un écart-type
      de 1. Indispensable pour la Ridge, dont la pénalité dépend de l'unité des
      variables ;
    - Ridge : régression linéaire (moindres carrés) + pénalité α × somme des
      coefficients², qui limite l'overfitting quand il y a beaucoup de variables
      (TF-IDF, BERT…).
    Le Pipeline garantit que médiane et standardisation sont réapprises sur la
    partie apprentissage de chaque fold : pas de fuite pendant la validation croisée.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ridge", Ridge()),
    ])


def tune_and_fit(X_train, y_train):
    """Choisit α par validation croisée chronologique sur le train, puis réentraîne.

    « Train-test split + cross-validation inside train » (cours de Data Science).
    La validation croisée est chronologique (TimeSeriesSplit, hors cours) : le
    train, trié par date, est coupé en 6 blocs successifs ; le fold 1 apprend
    sur le bloc 1 et est évalué sur le bloc 2, le fold 2 apprend sur les blocs
    1-2 et est évalué sur le bloc 3, etc. La validation est donc toujours dans
    le futur de l'apprentissage, comme pour le test.

    Pour chaque α, on calcule le RMSE moyen des 5 folds ; on garde le plus petit.
    GridSearchCV réentraîne ensuite le modèle avec ce α sur TOUT le train.
    Le jeu de test n'est jamais utilisé ici.

    Renvoie l'objet GridSearchCV entraîné :
    - search.best_params_["ridge__alpha"] : le α retenu ;
    - search.best_estimator_ : le modèle final, à appliquer au test ;
    - search.cv_results_ : le détail des scores pour chaque α.
    """
    search = GridSearchCV(
        make_model(),
        param_grid={"ridge__alpha": ALPHA_VALUES},
        cv=TimeSeriesSplit(n_splits=N_FOLDS),
        # scikit-learn cherche le score le plus GRAND : on lui donne donc le RMSE négatif
        scoring="neg_root_mean_squared_error",
        return_train_score=True,   # RMSE sur la partie apprentissage, pour contrôler l'overfitting
    )
    search.fit(X_train, y_train)
    return search


# ---------------------------------------------------------------------------
# 4. Les métriques
# ---------------------------------------------------------------------------

def evaluate(y_true, y_pred):
    """Calcule les trois métriques du protocole (sur l'échelle log10 des recettes).

    - RMSE : métrique principale, celle qui décide (pénalise les grosses erreurs) ;
    - MAE  : contrôle, moins sensible aux grosses erreurs. Un gain n'est jugé
             solide que s'il se retrouve en RMSE ET en MAE (important avec un
             test de 604 films) ;
    - R²   : pour présenter le gain par rapport à un modèle qui prédirait la moyenne.
    """
    return {
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R²": r2_score(y_true, y_pred),
    }
