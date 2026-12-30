# RQ3 — Robustness to missing modalities and visits

## Modality removed at test time (AUC)

| perturbation | mmln+moddrop(0.2) | mmln-no-moddrop |
|---|---|---|
| without Clinique | 0.852 | 0.844 |
| without Cognition | 0.838 | 0.836 |
| without Biomarqueurs LCR | 0.870 | 0.872 |
| without IRM | 0.884 | 0.884 |
| without PET | 0.851 | 0.852 |
| none (all modalities) | 0.887 | 0.888 |

## Random block masking (AUC)

| perturbation | mmln+moddrop(0.2) | mmln-no-moddrop |
|---|---|---|
| none | 0.887 | 0.888 |
| random:0.1 | 0.877 | 0.878 |
| random:0.2 | 0.873 | 0.868 |
| random:0.3 | 0.854 | 0.848 |
| random:0.4 | 0.848 | 0.841 |
| random:0.5 | 0.823 | 0.808 |
| random:0.6 | 0.815 | 0.802 |
| random:0.7 | 0.772 | 0.764 |

## Visits removed at test time (AUC)

| perturbation | mmln+moddrop(0.2) | mmln-no-moddrop |
|---|---|---|
| none | 0.887 | 0.888 |
| visits:anchor-only | 0.887 | 0.888 |
| visits:drop-50% | 0.878 | 0.878 |

## Modality dropout vs none (paired)

| comparison | n | delta_auc | ci_low | ci_high | p_value | significant | perturbation |
|---|---|---|---|---|---|---|---|
| mmln+moddrop(0.2) vs mmln-no-moddrop | 675 | 0.002 | -0.006 | 0.011 | 0.552 | False | none |
| mmln+moddrop(0.2) vs mmln-no-moddrop | 675 | 0.009 | -0.000 | 0.019 | 0.064 | False | drop:cog |
| mmln+moddrop(0.2) vs mmln-no-moddrop | 675 | 0.015 | 0.003 | 0.026 | 0.014 | True | random:0.5 |
| mmln+moddrop(0.2) vs mmln-no-moddrop | 675 | 0.005 | -0.003 | 0.014 | 0.222 | False | visits:anchor-only |

## Full summary

| method | perturbation | auc_mean | auc_std | delta_auc_vs_full | bacc_mean |
|---|---|---|---|---|---|
| mmln+moddrop(0.2) | none | 0.887 | 0.033 | 0.000 | 0.788 |
| mmln+moddrop(0.2) | drop:mri | 0.884 | 0.033 | -0.003 | 0.790 |
| mmln+moddrop(0.2) | drop:pet | 0.851 | 0.033 | -0.036 | 0.761 |
| mmln+moddrop(0.2) | drop:cog | 0.838 | 0.036 | -0.049 | 0.756 |
| mmln+moddrop(0.2) | drop:clin | 0.852 | 0.028 | -0.035 | 0.758 |
| mmln+moddrop(0.2) | drop:csf | 0.870 | 0.039 | -0.017 | 0.775 |
| mmln+moddrop(0.2) | random:0.1 | 0.877 | 0.037 | -0.010 | 0.786 |
| mmln+moddrop(0.2) | random:0.2 | 0.873 | 0.030 | -0.013 | 0.777 |
| mmln+moddrop(0.2) | random:0.3 | 0.854 | 0.034 | -0.033 | 0.751 |
| mmln+moddrop(0.2) | random:0.4 | 0.848 | 0.033 | -0.039 | 0.755 |
| mmln+moddrop(0.2) | random:0.5 | 0.823 | 0.050 | -0.064 | 0.745 |
| mmln+moddrop(0.2) | random:0.6 | 0.815 | 0.036 | -0.072 | 0.721 |
| mmln+moddrop(0.2) | random:0.7 | 0.772 | 0.047 | -0.115 | 0.692 |
| mmln+moddrop(0.2) | visits:anchor-only | 0.887 | 0.033 | -0.000 | 0.768 |
| mmln+moddrop(0.2) | visits:drop-50% | 0.878 | 0.033 | -0.009 | 0.777 |
| mmln-no-moddrop | none | 0.888 | 0.029 | 0.000 | 0.795 |
| mmln-no-moddrop | drop:mri | 0.884 | 0.034 | -0.004 | 0.789 |
| mmln-no-moddrop | drop:pet | 0.852 | 0.034 | -0.036 | 0.763 |
| mmln-no-moddrop | drop:cog | 0.836 | 0.033 | -0.052 | 0.752 |
| mmln-no-moddrop | drop:clin | 0.844 | 0.028 | -0.044 | 0.764 |
| mmln-no-moddrop | drop:csf | 0.872 | 0.038 | -0.016 | 0.780 |
| mmln-no-moddrop | random:0.1 | 0.878 | 0.031 | -0.010 | 0.782 |
| mmln-no-moddrop | random:0.2 | 0.868 | 0.033 | -0.020 | 0.773 |
| mmln-no-moddrop | random:0.3 | 0.848 | 0.035 | -0.040 | 0.760 |
| mmln-no-moddrop | random:0.4 | 0.841 | 0.032 | -0.047 | 0.757 |
| mmln-no-moddrop | random:0.5 | 0.808 | 0.048 | -0.079 | 0.722 |
| mmln-no-moddrop | random:0.6 | 0.802 | 0.033 | -0.085 | 0.718 |
| mmln-no-moddrop | random:0.7 | 0.764 | 0.042 | -0.124 | 0.685 |
| mmln-no-moddrop | visits:anchor-only | 0.888 | 0.028 | 0.000 | 0.761 |
| mmln-no-moddrop | visits:drop-50% | 0.878 | 0.033 | -0.009 | 0.785 |
