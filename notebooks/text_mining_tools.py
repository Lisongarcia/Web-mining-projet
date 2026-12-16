# Outils du notebook 04_text_mining_rahima (écrit automatiquement par le notebook)
import zlib

import numpy as np
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.base import BaseEstimator, TransformerMixin


def stable_hash(text):
    # Fonction de hachage fixe (zlib.crc32) : Doc2Vec donne le même résultat à chaque exécution
    return zlib.crc32(text.encode("utf-8"))


class Doc2VecVectorizer(BaseEstimator, TransformerMixin):
    # Doc2Vec (gensim) utilisable dans un Pipeline scikit-learn : fit = entraîner, transform = vecteurs

    def __init__(self, text_column="clean_lead_plot", vector_size=100, dm=0, window=5, min_count=5, epochs=40, seed=42):
        self.text_column = text_column   # colonne de texte utilisée
        self.vector_size = vector_size   # nombre de coordonnées par texte
        self.dm = dm                     # 1 = PV-DM, 0 = PV-DBOW
        self.window = window             # mots de contexte de chaque côté
        self.min_count = min_count       # mots vus moins de min_count fois ignorés
        self.epochs = epochs             # passages sur les textes
        self.seed = seed                 # graine du hasard

    def _texts(self, X):
        return X[self.text_column] if hasattr(X, "columns") else X

    def fit(self, X, y=None):
        # Chaque texte non vide devient un « document étiqueté » : sa liste de mots et un numéro
        documents = [TaggedDocument(text.split(), [number]) for number, text in enumerate(self._texts(X)) if text]
        self.model_ = Doc2Vec(documents, vector_size=self.vector_size, dm=self.dm, window=self.window,
                              min_count=self.min_count, epochs=self.epochs, seed=self.seed,
                              workers=1, hashfxn=stable_hash)
        return self

    def transform(self, X):
        texts = self._texts(X)
        vectors = np.zeros((len(texts), self.vector_size))   # texte vide (pas de page) → vecteur nul
        for row, text in enumerate(texts):
            words = text.split()
            if words:
                self.model_.random.seed(self.seed)            # même graine pour chaque film
                vectors[row] = self.model_.infer_vector(words, epochs=self.epochs)
        return vectors
