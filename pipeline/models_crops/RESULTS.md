# Results

## Backbone comparison

| Backbone | Classes | Accuracy | Macro-F1 | best_C |
|---|---|---|---|---|
| dinov2_vits14 | 14 | 0.9506 | 0.9507 | 0.05 |

## dinov2_vits14 — per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| wild_boar | 0.846 | 0.948 | 0.894 | 58 |
| hog_deer | 0.898 | 0.898 | 0.898 | 59 |
| sambar | 0.914 | 0.914 | 0.914 | 58 |
| swamp_deer | 0.932 | 0.917 | 0.924 | 60 |
| wild_water_buffalo | 0.906 | 0.967 | 0.935 | 60 |
| barking_deer | 0.972 | 0.921 | 0.946 | 38 |
| rhino | 0.950 | 0.950 | 0.950 | 60 |
| gaur | 0.966 | 0.950 | 0.958 | 60 |
| elephant | 0.983 | 0.950 | 0.966 | 60 |
| golden_jackal | 1.000 | 0.950 | 0.974 | 60 |
| tiger | 0.967 | 0.983 | 0.975 | 59 |
| leopard | 1.000 | 0.983 | 0.991 | 59 |
| rhesus_macaque | 1.000 | 0.983 | 0.991 | 59 |
| sloth_bear | 1.000 | 0.983 | 0.991 | 59 |

- Weakest: wild_boar (0.89), hog_deer (0.90), sambar (0.91), swamp_deer (0.92)
- Strongest: tiger (0.97), leopard (0.99), rhesus_macaque (0.99), sloth_bear (0.99)
