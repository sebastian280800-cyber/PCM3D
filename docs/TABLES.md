# Aggregate table dictionary

The original exports are preserved. Group labels in the Phase 2E tables are serialized Python tuples. The renderer parses them with `ast.literal_eval`. Continuous lengths and distances are in mm, volumes in mm³ or cm³ as marked, angles in degrees and Dice in [0, 1].

| File | Rows | Unit and keys |
|---|---:|---|
| [descriptive_summary.csv](../results/descriptive_summary.csv) | 386 | Dataset × mode × QC subset × structure or ray group × metric. `n` counts nonmissing observations and `n_cases` counts their distinct case IDs. |
| [exploratory_paired_tests.csv](../results/exploratory_paired_tests.csv) | 46 | Within-case median delta per group, then an across-case test. Canonical rays only for same-ray comparisons. |
| [laterality_counts.csv](../results/laterality_counts.csv) | 6 | Selection, lesion count, unique case count and subject proxies. Near-midline overlaps left and right. |
| [paired_corridor_contrasts.csv](../results/paired_corridor_contrasts.csv) | 2,160 | Cohort × side stratum × bilateral family × metric and optional arterial role and threshold. Each of 12 Holm families contains 180 comparisons. |
| [arterial_symmetry.csv](../results/arterial_symmetry.csv) | 72 | Two spaces × four arteries × three thresholds × three plane shifts. Dice uses mirrored left. Volume asymmetry uses unmirrored channels. |
| [registration_symmetry_effect.csv](../results/registration_symmetry_effect.csv) | 12 | One zero-shift row per artery and threshold. Change equals SRI24 Dice minus MNI Dice. |

## Reading the values

- The eligible and complete cohorts contain 156 and 152 lesions. The canonical-complete and complete rows coincide because there are zero exact midline cases in this snapshot.
- For continuous comparisons, use the `effect` column. Subtracting the marginal medians can give a different answer. The quartiles describe paired differences, not confidence limits.
- For binary contrasts the effect is in percentage points. The historical quartiles remain on the underlying −1 to 1 paired-difference scale.
- A blank arterial role or threshold is expected for a geometry-only row. The role BA designates the basilar artery. ICA, PCA, PCoA and VA denote internal carotid, posterior cerebral, posterior communicating and vertebral arteries.
- In the strict subset the brainstem Dice median is 0.709 across 94 cases. The cerebellum median is 0.817 across 93 cases. These are overlaps between two representations of anatomy.
- Volume asymmetry is the signed normalized difference (right − left) / (right + left).

## What the verifier establishes

For each adjustment family the verifier sorts the supplied raw p values, multiplies by the descending number of hypotheses, applies a running maximum and caps the result at 1. It checks all 2,206 adjusted values, reconciles paired denominators, checks ordered summary quantiles and recomputes zero-shift differences and volume asymmetry. It cannot infer the raw paired samples from these summaries.
