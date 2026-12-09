# OTTO – Système de recommandation multi-objectifs

Prédiction des **clicks**, **ajouts au panier (carts)** et **commandes (orders)** à partir des événements précédents d'une session e-commerce (compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system)).

## 🎥 Vidéo de présentation du projet

[▶️ Regarder la vidéo explicative du projet OTTO](https://drive.google.com/file/d/12_nnmTfrEdMisufgLv2-QZsSQsfAzNSV/view?usp=drive_link)

Cette vidéo présente le fonctionnement du système de recommandation, les différentes étapes du pipeline, les modèles utilisés ainsi que les résultats obtenus.

![Graphical abstract](assets/graphical_abstract.png)

## Pipeline détaillé

![Pipeline détaillé](assets/pipeline_detaille.png)

## Résultats

Métrique : **Recall@20 pondéré** (clicks 0,10 · carts 0,30 · orders 0,60). Soumission sur **l'ensemble complet** du test (1 671 803 sessions, 5 015 409 lignes).

| Évaluation | Score |
|---|---|
| Kaggle – score public | **0,57861** |
| Kaggle – score privé | **0,57816** |
| Validation locale (XGBoost Ranker) | 0,5655 |

> La soumission a été faite sur Kaggle **après la date limite** de la compétition (pas de classement officiel).

Validation locale (30 000 sessions ; Popularité sur 150 000 sessions) :

| Modèle | clicks | carts | orders | pondéré |
|---|---|---|---|---|
| Popularité | 0,0084 | 0,0076 | 0,0069 | 0,0072 |
| Revisit pondéré | 0,3290 | 0,3119 | 0,5863 | 0,4782 |
| **XGBoost Ranker** | **0,5080** | **0,4113** | **0,6522** | **0,5655** |

Le score local (0,5655) est cohérent avec le score Kaggle (0,578), ce qui valide le protocole de validation.

## Approche

Pipeline en deux étapes classique pour la recommandation : **génération de candidats → re-classement**.

1. **Données** : conversion `train.jsonl` (12,9 M sessions, 216,7 M événements) et `test.jsonl` en Parquet (`int32`, timestamps en secondes) pour réduire la mémoire.

2. **Validation locale** : 150 000 sessions tirées dans les 7 derniers jours du train ; chaque session est coupée à une position aléatoire (partie « entrée » / partie « cible »). L'historique d'avant la coupure globale sert à construire les modèles, ce qui évite les fuites temporelles.

3. **Génération de candidats** (6 sources) :
   - *Revisit* : produits déjà vus dans la session ;
   - *Co-visitation* « temps » (poids croissant avec la date), « type » (poids par type d'événement), « achats » (carts/orders, fenêtre 14 jours) ;
   - *Word2Vec* (32 dimensions, skip-gram) avec voisins calculés sur GPU (CuPy) ;
   - *Popularité* en complément.

   Fusion en **100 candidats par session** (recall des candidats : 0,60 clicks / 0,51 carts / 0,73 orders).

4. **Feature engineering** : 27 variables – session (6), produit et taux de conversion (6), interaction session×produit (4), rang par source (6), scores des sources (5).

5. **Ranking** : 3 `XGBRanker` (`rank:pairwise`, GPU), un par type, avec arrêt précoce sur NDCG@20. Entraînement sur 120 000 sessions, validation sur 30 000, sous-échantillonnage des négatifs (25 %).

6. **Inférence** : matrices de co-visitation et popularité reconstruites sur **train + test**, puis prédiction du Top-20 pour chaque session et chaque type.

## Étude d'ablation

Chute du score pondéré lorsqu'on retire un groupe de variables (`results/ablation.csv`) :

| Groupe retiré | Δ pondéré |
|---|---|
| Interaction (`in_*`, `since_last`) | −0,0100 |
| Produit (popularité, conversion) | −0,0058 |
| Scores des sources | −0,0011 |
| Session | −0,0000 |

Les features d'interaction et de produit sont les plus utiles. Retirer une source seule change peu le score (écarts de l'ordre de ±0,001, proches du bruit d'une exécution rapide à 300 arbres) : les sources sont largement redondantes.

## Structure du dépôt

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── otto_recsys.ipynb          # notebook complet avec sorties
├── assets/
│   ├── graphical_abstract.png # résumé graphique (pipeline + technologies)
│   ├── graphical_abstract.svg
│   ├── pipeline_detaille.png  # version explicative étape par étape
│   └── pipeline_detaille.svg
└── results/
    ├── ranker_results.csv
    ├── ablation.csv
    └── candidate_recall.csv
```

## Reproduire

1. Lancer le notebook sur Kaggle avec le jeu de données de la compétition (`/kaggle/input/competitions/otto-recommender-system`) et un GPU (T4).
2. Installer les dépendances : `pip install -r requirements.txt`.
3. Exécuter les cellules dans l'ordre. **Durée totale ≈ 11 h 30** (co-visitation sur 14,5 M de sessions : environ 2,6 h au total, Word2Vec ≈ 21 min, inférence test ≈ 76 min).
4. Le fichier `submission.csv` (≈ 820 Mo) est généré dans `/kaggle/working/`.

Les données brutes, les fichiers `.npy` / `.parquet` intermédiaires et `submission.csv` ne sont pas versionnés (voir `.gitignore`).

## Limites et pistes d'amélioration

- Co-visitation limitée aux 30 derniers événements par session et aux 30 meilleurs voisins par produit.
- Une seule graine, pas de validation croisée du ranker.
- Pistes : plus de candidats (≥ 200), embeddings plus riches (GRU4Rec / Transformer), features temporelles de session, ensemble de plusieurs rankers.

## Auteur

*EDAHMANI Ayoub* – Université Sidi Mohamed Ben Abdellah, FSDM, Fès.

## Référence

Wand A., Normann P., Baumeister S., Wilm T., Reade W., Demkin M. *OTTO – Multi-Objective Recommender System*. Kaggle, 2022.
