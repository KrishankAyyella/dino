# species.yaml activity phases vs LILA timestamps (for the ecologist, PLAN 3.2)

`phase:` in `pipeline/species.yaml` is hand-assigned ("day" / "night"). LILA SWG/WCS frames carry timestamps; night = 18:00-05:59 on the stored clock
(`exp01b`, `exp09 P4`). Share of each species' LILA evaluation frames taken at night, for the 14 species with >= 20 timestamped frames.
LILA is Indochina / WCS global, so this is a rough check of the *labels*, not the Kaziranga truth.

| species | yaml phase | observed night share | verdict |
|---|---|---|---|
| wild_boar | day | 11% | consistent |
| yellow_throated_marten | day | 14% | consistent |
| tiger | day | 24% | consistent |
| barking_deer | day | 30% | consistent |
| asiatic_black_bear | night | 32% | CONTRADICTS |
| hog_badger | night | 43% | CONTRADICTS |
| elephant | day | 46% | consistent |
| binturong | night | 53% | consistent |
| sambar | day | 55% | CONTRADICTS |
| leopard | day | 63% | CONTRADICTS |
| leopard_cat | night | 84% | consistent |
| large_indian_civet | night | 96% | consistent |
| asian_palm_civet | night | 97% | consistent |
| small_indian_civet | night | 97% | consistent |

Notes for the reviewer:
* 4 of 14 disagree with the yaml label (and elephant, 46 % night, is borderline), so the field is unreliable as a prior (it gave +0.1 pt when used as one, exp09 P4).
* Several species are crepuscular or cathemeral; a binary day/night tag is the wrong representation. Suggested replacement: three numbers per species
  (diurnal / crepuscular / nocturnal share) estimated from Balipara timestamps once available.
* Please also confirm the *presence in Kaziranga* of each roster species and add livestock / look-alike notes (domestic buffalo vs wild water buffalo, cattle vs gaur).
