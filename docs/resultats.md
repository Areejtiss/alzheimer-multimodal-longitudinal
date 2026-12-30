# Résultats

> **Source des données : jeu synthétique au schéma ADNIMERGE** (2 400 sujets, `configs/default.yaml`).
> Ces chiffres valident le pipeline et la méthode d'évaluation. Ce ne sont **pas** des résultats
> cliniques : pour conclure sur la maladie, il faut relancer la même commande sur ADNI
> (`--set data.source=adni`).
>
> Pour reproduire : `alzprog experiment all` (environ 25 minutes sur un portable à 8 cœurs, CPU seul).
> Tableaux complets : [`docs/results/`](results/).

## Cohorte

| Étape | Sujets |
|---|---|
| Sujets dans la source | 2 400 |
| Exclus : pas MCI à t₀ (CN ou Alzheimer au départ) | 1 264 |
| Exclus : censurés (stables, mais suivi < 36 mois) | 461 |
| **Cohorte** | **675** (288 pMCI, soit 42,7 % ; 387 sMCI) |
| Historique de 3 visites, 2 visites, 1 visite | 571, 99, 5 |

Protocole : 5 plis stratifiés par sujet × 3 graines, soit 15 modèles par configuration.
Les valeurs sont des moyennes ± écart-type sur les plis. Les Δ sont des bootstraps appariés
(1 000 tirages) sur les prédictions hors pli, moyennées sur les graines.

## RQ1 : la fusion multimodale améliore-t-elle la prédiction ? **Oui.**

![RQ1](figures/rq1_auc.png)

| Entrées | AUC | Balanced acc. |
|---|---|---|
| IRM seule | 0,656 ± 0,045 | 0,616 |
| Clinique seule | 0,693 ± 0,046 | 0,649 |
| LCR seul | 0,711 ± 0,046 | 0,620 |
| PET seul | 0,758 ± 0,032 | 0,666 |
| Cognition seule (meilleure modalité unique) | 0,767 ± 0,037 | 0,682 |
| Imagerie (IRM + PET) | 0,797 ± 0,032 | 0,714 |
| Tout sauf la cognition | 0,857 ± 0,033 | 0,762 |
| **Toutes les modalités (MMLN)** | **0,887 ± 0,033** | **0,788** |
| Baseline : régression logistique | 0,910 ± 0,028 | 0,810 |
| Baseline : HistGradientBoosting | 0,894 ± 0,033 | 0,796 |

- Multimodal contre meilleure modalité seule (cognition) : **ΔAUC = +0,118 [0,081 ; 0,153]**, significatif.
- Toutes les comparaisons avec une configuration unimodale ou partielle sont significatives, y compris contre « tout sauf la cognition » (+0,038) : chaque modalité apporte une information propre.
- Sur les 142 sujets qui ont toutes les modalités, l'AUC atteint 0,935. Quand une modalité est présente, elle est plus informative (PET seul : 0,885 sur ce sous-groupe).
- **Point honnête** : la régression logistique fait légèrement mieux que le réseau (Δ = −0,023 [−0,039 ; −0,009]). Avec 675 sujets et des relations surtout monotones, un modèle linéaire bien régularisé est très difficile à battre ; c'est un phénomène classique sur les petites données tabulaires. Changer le critère d'early stopping ne comble pas l'écart ([ablation](results/ablation_monitor.md) : +0,005, non significatif).

## RQ2 : l'historique longitudinal améliore-t-il la prédiction ? **Non, sur ce jeu.**

![RQ2](figures/rq2_auc.png)

| Méthode (même instant de prédiction t₀) | AUC |
|---|---|
| Statique (visite d'ancrage seule) | 0,892 ± 0,034 |
| Longitudinal, GRU | 0,887 ± 0,033 |
| Longitudinal, Transformer | 0,890 ± 0,034 |
| Longitudinal, moyenne | 0,886 ± 0,028 |
| LogReg statique, puis avec les pentes | 0,910, puis 0,903 |
| HGB statique, puis avec les pentes | 0,894, puis 0,894 |

- GRU contre statique : Δ = −0,007 [−0,020 ; 0,006], **non significatif**. Le résultat est le même pour les baselines, avec ou sans pentes, et sur le sous-groupe des sujets ayant au moins 2 visites.
- **Explication** : sur 12 mois, le changement d'un marqueur (par exemple environ 3 % d'atrophie hippocampique par an chez un pMCI) est du même ordre que le bruit de mesure d'une visite. Et l'état actuel, à t₀, résume déjà l'essentiel de l'information. Le test RQ3 le confirme : ne garder que la visite d'ancrage au moment du test ne change pas l'AUC du GRU (0,887). Le réseau a appris à s'appuyer sur t₀.
- Hypothèse à tester : avec un historique plus long (24 mois et plus), les pentes dépasseraient le bruit de mesure. Prochaine étape : `--set cohort.history_window=24` sur ADNI.

## RQ3 : le modèle est-il robuste aux données manquantes ? **Oui, sa performance baisse progressivement.**

![RQ3](figures/rq3_random_missing.png)

**Modalité retirée au moment du test** (le modèle a été entraîné avec toutes les modalités) :

| Modalité retirée | AUC | Δ |
|---|---|---|
| aucune | 0,887 | — |
| IRM | 0,884 | −0,003 |
| LCR | 0,870 | −0,017 |
| Clinique (âge, APOE4…) | 0,852 | −0,035 |
| PET | 0,851 | −0,036 |
| Cognition | 0,838 | −0,049 |

- Le modèle ne plante jamais et reste au-dessus de 0,83 quelle que soit la modalité absente. Sans cognition, il reste meilleur que la meilleure modalité seule (0,838 contre 0,767).
- **Masquage aléatoire** des blocs (visite, modalité) : la baisse est régulière, 0,887 → 0,848 (40 % masqués) → 0,772 (70 % masqués).
- **Modality dropout** : il n'a pas d'effet sans données manquantes (+0,002, n.s.), mais il devient **significatif quand les données manquent beaucoup** : +0,015 [0,003 ; 0,026] avec 50 % des blocs masqués. C'est exactement le rôle attendu.
- **Visites retirées** : retirer 50 % des visites antérieures coûte −0,009 ; ne garder que l'ancrage ne coûte rien (voir RQ2).

## Synthèse

| | Réponse sur le jeu synthétique | Preuve |
|---|---|---|
| RQ1 | **Oui** : +0,118 d'AUC par rapport à la meilleure modalité seule | bootstrap apparié, IC excluant 0 |
| RQ2 | **Non** : pas de gain avec un historique de 12 mois | Δ non significatif, sur toutes les méthodes |
| RQ3 | **Oui** : dégradation progressive ; le *modality dropout* aide quand les données manquent beaucoup | courbe AUC = f(p), +0,015 à p = 0,5 |

## Limites

1. **Données synthétiques** : le générateur détermine en partie la réponse. La méthode est validée, mais la conclusion clinique exige ADNI.
2. **Petit échantillon** (675 sujets) : un modèle linéaire reste compétitif. Le réseau se justifie surtout par sa **gestion native des données manquantes** et par sa capacité à intégrer des modalités brutes (le CNN 3D est prêt).
3. Validation externe (OASIS-3, multi-sites) non réalisée : le chargeur OASIS-2 est prêt, OASIS-3 reste à faire.
