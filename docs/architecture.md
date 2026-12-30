# Architecture technique et justification des choix

## 1. Flux de bout en bout

```
ADNIMERGE.csv ─┐
OASIS-2 csv  ──┼─► ETL (pandas | Spark) ─► format long commun ─► cohorte + étiquettes ─► parquet
synthétique  ──┘     nettoyage, mois,        sujet × visite         t₀, pMCI/sMCI,
                     ICV, déduplication                             rapport d'attrition
                                                     │
            validation croisée par sujet (5 plis × 3 graines, plis identiques pour toutes les méthodes)
                                                     │
     ┌───────────────────── pour chaque pli ─────────┴──────────────────────────┐
     │ Standardizer ajusté sur les sujets d'entraînement                         │
     │ tenseurs x, feat_mask, mod_mask, visit_mask, dt                           │
     │ entraînement (early stopping sur l'AUC de validation), seuil de Youden    │
     │ prédiction sur le test (+ perturbations RQ3)                              │
     └───────────────────────────────────────────────────────────────────────────┘
                                                     │
                  prédictions hors pli ─► métriques (moyenne ± écart-type), bootstrap apparié ΔAUC
```

## 2. Définition de la tâche

| Élément | Valeur | Raison |
|---|---|---|
| Population | MCI à la visite d'ancrage t₀ | Le cas où la prédiction est cliniquement utile |
| Historique | visites aux mois 0, 6 et 12 (≤ 12) | Les visites ADNI des sujets MCI ; RQ2 compare 1 visite à 3 |
| t₀ | dernière visite de l'historique avec un diagnostic | Le même instant de prédiction pour le cadre statique et le cadre longitudinal |
| Étiquette | démence dans ]t₀, t₀ + 36 mois] | L'horizon standard pMCI/sMCI de la littérature |
| Censure | sujet stable dont le suivi est < 36 mois → exclu | Sinon un « faux stable » serait compté comme sMCI |

Pour éviter les fuites, quatre règles s'appliquent : aucune visite postérieure à t₀ en entrée, le
diagnostic n'est jamais une entrée, la normalisation est ajustée par pli, et le découpage se fait
par sujet. Chaque règle est couverte par un test (`tests/test_cohort.py`, `tests/test_dataset.py`).

## 3. Le réseau (31 105 paramètres avec les 5 modalités)

| Étape | Forme | Détail |
|---|---|---|
| Entrée | `x, feat_mask` : [B, T, F] ; `mod_mask` : [B, T, M] ; `dt` : [B, T] | F = 22 variables, M = 5 modalités, T ≤ 3 |
| Encodeur de modalité | [B, T, F_m] → [B, T, 32] | `Linear(2F_m → 64) → GELU → Dropout → Linear(→ 32) → LayerNorm`, entrée `[x·masque, masque]` |
| Fusion | [B·T, M, 32] → [B·T, 32] | + embedding de type de modalité ; MultiheadAttention (4 têtes) avec *key padding mask* ; FFN ; moyenne masquée |
| Temporel | [B, T, 32] → [B, 32] | `h_t + TimeEncoding(dt)`, GRU sur séquences empaquetées (`pack_padded_sequence`), dernier état caché |
| Tête | [B, 32] → [B] | `Linear → GELU → Dropout → Linear` (logit) |

**Perte** : `BCEWithLogits` avec `pos_weight = n_négatifs / n_positifs`.
**Optimisation** : AdamW (lr = 1e-3, weight decay = 1e-4), batch de 64, *gradient clipping* à 1.
**Early stopping** : arrêt après 20 époques sans amélioration de l'AUC de validation, puis restauration des meilleurs poids.

### Gestion des données manquantes, à trois niveaux

1. **Variable** : le masque est donné en entrée de l'encodeur. Une valeur absente vaut 0 et son masque vaut 0, ce qui la distingue d'une valeur mesurée égale à la moyenne.
2. **Modalité** : la modalité est retirée des clés de l'attention. Le réseau combine les modalités présentes, sans rien imputer.
3. **Visite** : les séquences sont de longueur variable (GRU empaqueté), et l'écart de temps réel est encodé par Δt.

Le *modality dropout* (p = 0,2) masque au hasard des modalités présentes pendant l'entraînement,
sans jamais vider une visite. Le réseau voit ainsi des combinaisons de modalités qu'il ne
rencontrerait pas autrement, et n'apprend pas à dépendre d'une seule modalité.

## 4. Pourquoi ces choix plutôt que d'autres

| Question | Réponse |
|---|---|
| Pourquoi pas un CNN 3D sur l'IRM brute ? | Environ 800 sujets MCI dans ADNI. Un CNN 3D a des millions de paramètres et surapprend ; il faut un GPU et un prétraitement lourd. Les volumes FreeSurfer (hippocampe, entorhinal) résument l'essentiel du signal d'atrophie. Le module `cnn3d.py` est prêt pour une extension. |
| Pourquoi l'attention plutôt qu'une concaténation ? | La concaténation impose d'imputer les blocs manquants (PET absent chez environ 50 % des sujets) et ne modélise pas les interactions. L'attention masquée ignore proprement les absents, et ses poids peuvent s'inspecter (`modality_attention`). |
| Pourquoi un GRU plutôt qu'un Transformer ? | Trois visites au maximum et peu de sujets : le GRU a moins de paramètres et un biais d'ordre naturel. Le Transformer est évalué en ablation (RQ2). |
| Pourquoi encoder Δt ? | Les visites sont irrégulières (visites manquées, décalages de dates). Une séquence sans le temps confondrait « 6 mois » et « 12 mois ». |
| Pourquoi l'AUC ? | Elle ne dépend pas du seuil ni de la prévalence. La balanced accuracy est donnée avec un seuil choisi sur la validation. |
| Pourquoi plusieurs graines ? | Avec environ 135 sujets par pli de test, l'écart-type de l'AUC est d'environ 0,03 : une seule graine ne permet pas de conclure. |
| Pourquoi un bootstrap apparié ? | Les deux modèles sont évalués sur les mêmes sujets : la variance due aux sujets s'annule, et le test est plus puissant qu'une comparaison de moyennes. |
| Pourquoi Spark ? | Les fonctions de fenêtre par sujet passent à l'échelle de façon quasi linéaire (Dritsas et al., 2025) pour des cohortes plus grandes (UK Biobank, données multi-sites). Le moteur pandas donne la même sortie, ce qui est testé. |
| Pourquoi des données synthétiques ? | ADNI exige un accord d'utilisation et ne peut pas être redistribué. Le générateur reproduit le schéma, les données manquantes et la cascade des biomarqueurs : le pipeline est validé dès le clonage du dépôt, et ADNI se branche avec `--set data.source=adni`. |

## 5. Reproductibilité

- Toute la configuration est dans `configs/default.yaml` ; la commande et la configuration suffisent à refaire une expérience.
- Graines fixées (python, numpy, torch, algorithmes déterministes) ; les plis en parallèle donnent les mêmes résultats qu'en série (testé).
- CI GitHub Actions : ruff, pytest, et un job Spark qui vérifie l'équivalence des deux ETL.
