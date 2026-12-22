# From a spatial phenotype to a paired measurement

## Cohort definition

[Phase 1C](../scripts/PCM_PHASE1C_OBJECTIVE_COHORT_v1_5.py) derives a pontine surrogate from SRI24 LPBA40 brainstem label 182. The primary inclusion rule requires the centroid inside the strict ventral peripontine region and at least 10% of the tumor core overlapping that region. Corridor eligibility additionally requires a core volume of at least 0.50 cm³. These spatial rules do not establish a histological subtype or site of origin.

The [Phase 2A code](../scripts/PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py) reconstructs connected components of labels 1 and 3 using 18-connectivity. It retains components of at least 50 voxels, orders them by volume and selects the prespecified rank. The surface sample for angle measurements is capped at 12,000 points.

## Geometry held fixed

| Family | Side | Central azimuth | Central elevation | Azimuth offsets |
|---|---|---:|---:|---:|
| Endoscopic endonasal transclival | Midline | 0° | 0° | ±10° and 0° |
| Anterior petrosal, Kawase | Left and right | 45° | 20° | ±15° and 0° |
| Posterior petrosal, retrolabyrinthine | Left and right | 90° | 5° | ±15° and 0° |
| Retrosigmoid | Left and right | 135° | 0° | ±15° and 0° |

Each side uses elevation offsets of −10°, 0° and +10°. The model therefore evaluates seven central directions and 56 perturbations per lesion. The synthetic analytic demo uses its own axis convention and angular grid.

1. Place the source 150 mm from the pontine surrogate centre in world RAS coordinates. Azimuth starts along the anterior axis and lateral directions are reflected by side.
2. Trace towards the core centroid at a maximum step of 0.5 mm. The first sample inside brain support supplies the entry point.
3. Extend the centreline 20 mm past the centroid and record first lesion contact. A ray without a valid intersection cannot supply the metric.
4. Measure depth from entry to contact. Pre-contact mask samples use nearest-neighbour indexing. If the first sample already touches the lesion the historical implementation retains one sample for the pre-contact measurements.
5. For clearance, interpolate the distance field linearly. Intersection lengths sum binary samples multiplied by actual step length. Finite sampling and the voxel grid both affect these values.

## Comparing masks

[Integral v1.1](../scripts/PCM_PHASE2E7_INTEGRAL_v1_1.py) imports [the v1.1 helper](../scripts/PCM_PHASE2E4B_ATLAS_MRI_CONCORDANCE_v1_1.py) and the exact Phase 2A implementation. It checks the target centroid, first contact, prior intersection lengths and brainstem clearance. The entry and ray remain fixed while the masks change. A reconstructed-volume discrepancy is recorded for provenance. It does not by itself reject the reconstruction.

The helper assumes an orthogonal, 1 mm, RAS grid. For brainstem and cerebellum, it computes Dice, Jaccard, the mean of both directed mean surface distances and the larger of the two directed 95th-percentile distances. Distances use voxel centres. The fourth ventricle contributes MRI measurements only.

Strict QC uses ACCEPT. Expanded QC also includes ACCEPT_WITH_CAUTION. REJECT is excluded from these analytic subsets. The [lock script](../scripts/PCM_PHASE2E6E_LOCK.py) records a limitation covering 414 expansion structures without a new visual review during harmonization. Neither masks nor approvals are bundled.

## Within-case and within-lesion comparisons

Phase 2E collapses repeated lesions or canonical rays to a median within case for each comparison, then tests signed deltas using Wilcoxon signed ranks. The change is MRI-derived minus atlas-derived. Holm adjustment is performed within dataset and QC subset.

[Final Phase 2F](../extensions/phase2f_final/PCM_PHASE2F_LATERALITY.py) assigns side from the signed lateral displacement relative to the pontine reference. It pairs ipsilateral and contralateral rays within a lesion and excludes the midline family from paired contrasts. Continuous effects are medians of differences. Binary effects are mean paired differences in percentage points, with an exact binomial test of discordant pairs. Holm families are defined by cohort and stratum.

A sensitivity analysis retains one lesion per identifier prefix, choosing the largest core with lesion ID as a tie-break. Another excludes absolute offsets under 5 mm. Repeated observations may share a subject. These tests remain exploratory.

## Arterial symmetry

Left probability channels are reflected in physical coordinates and compared with right channels at 0.05, 0.10 and 0.20. Plane shifts are −2, 0 and +2 mm around the MNI origin or SRI24 pontine reference. The latter is a surrogate for the midsagittal plane. A change in mirrored Dice combines registration, interpolation and the plane convention. It cannot isolate a biological difference or an operative hazard.

The final implementation clips probability arrays to [0,1] in memory before reflection after finite-value and numerical-tolerance checks. See [manuscript evidence](MANUSCRIPT_EVIDENCE.md) for the archived implementation and vascular concordance exports.
