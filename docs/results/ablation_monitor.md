# Ablation — early-stopping criterion

| method | AUC | AUPRC | BACC | SENS | SPEC | BRIER |
|---|---|---|---|---|---|---|
| multi:all | 0.887 ± 0.033 | 0.861 ± 0.033 | 0.788 ± 0.048 | 0.756 ± 0.125 | 0.820 ± 0.069 | 0.147 ± 0.034 |
| baseline:logreg-all | 0.910 ± 0.028 | 0.888 ± 0.033 | 0.810 ± 0.040 | 0.800 ± 0.108 | 0.821 ± 0.086 | 0.124 ± 0.022 |
| baseline:hgb-all | 0.894 ± 0.033 | 0.870 ± 0.035 | 0.796 ± 0.052 | 0.805 ± 0.110 | 0.787 ± 0.125 | 0.134 ± 0.027 |
| multi:all monitor=loss | 0.890 ± 0.031 | 0.864 ± 0.031 | 0.792 ± 0.042 | 0.788 ± 0.117 | 0.797 ± 0.069 | 0.143 ± 0.026 |
| static monitor=loss | 0.892 ± 0.030 | 0.871 ± 0.031 | 0.793 ± 0.043 | 0.763 ± 0.092 | 0.823 ± 0.076 | 0.138 ± 0.021 |

| comparison | n | delta_auc | ci_low | ci_high | p_value | significant |
|---|---|---|---|---|---|---|
| multi:all monitor=loss vs multi:all | 675 | 0.005 | -0.001 | 0.012 | 0.080 | False |
| multi:all monitor=loss vs baseline:logreg-all | 675 | -0.018 | -0.031 | -0.004 | 0.012 | True |
| multi:all monitor=loss vs baseline:hgb-all | 675 | -0.009 | -0.023 | 0.006 | 0.242 | False |
| multi:all monitor=loss vs static monitor=loss | 675 | -0.004 | -0.016 | 0.006 | 0.430 | False |
