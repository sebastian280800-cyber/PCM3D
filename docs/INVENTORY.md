# Code inventory

Archived filenames retain their original version identifiers. Unchanged means byte-identical to the source file. Guarded files are for inspection until [local recovery](REPRODUCTION.md). Reading a script alone cannot establish whether its phase completed successfully.

## Which version to use

| Stage | Entry point and dependency |
|---|---|
| 1A–1B4 | Prescreen, adjudication and coordinate checks. Historical review labels are separate from the objective definition. |
| 1C | Objective cohort v1.5 supplies the eligibility table, reference definitions and masks. |
| 2A | Corridor model v1.0 is the hash-locked geometry source for Phase 2E7. |
| 2B–2C1 | Generators missing. Laterality consumes the original normalized table, corrected arterial table and channel volumes. |
| 2D | Xuvessel model reconstruction, pilot v1.1 and vascular concordance. Separate inference environment. |
| 2E1–2E3 | Spatial checks, pilot selection, batch inference and QC evidence. |
| 2E4 | Use Reference Gate v1.1 and Atlas MRI Concordance v1.1. Earlier versions remain for reference. |
| 2E5–2E6 | Expansion, CPU/GPU bridge and QC code are partial. Historical cloud notebooks require private storage. |
| 2E7 | Use Integral v1.1 with Phase 2A v1.0 and the Phase 2E4B v1.1 helper. |
| 2F | Laterality, sensitivity cohorts, mirrored arterial symmetry and paired tests. |

## Historical Python files

| File | Repository copy |
|---|---|
| [PCM_PHASE1A_PRESCREEN_v1_1_LOW_MEMORY.py](../scripts/PCM_PHASE1A_PRESCREEN_v1_1_LOW_MEMORY.py) | Unchanged |
| [PCM_PHASE1B2_ADJUDICATION_VIEWER_v1_1.py](../scripts/PCM_PHASE1B2_ADJUDICATION_VIEWER_v1_1.py) | Unchanged |
| [PCM_PHASE1B3_ATLAS_ADJUDICATION_v1_1.py](../scripts/PCM_PHASE1B3_ATLAS_ADJUDICATION_v1_1.py) | Unchanged |
| [PCM_PHASE1B4_REGISTRATION_AUDIT_v1_0.py](../scripts/PCM_PHASE1B4_REGISTRATION_AUDIT_v1_0.py) | Unchanged |
| [PCM_PHASE1B_REVIEW_v1_0.py](../scripts/PCM_PHASE1B_REVIEW_v1_0.py) | Unchanged |
| [PCM_PHASE1C_OBJECTIVE_COHORT_v1_5.py](../scripts/PCM_PHASE1C_OBJECTIVE_COHORT_v1_5.py) | Unchanged |
| [PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py](../scripts/PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py) | Unchanged |
| [PCM_PHASE2D0_REBUILD_XUVESSEL_MODEL_v1_0.py](../scripts/PCM_PHASE2D0_REBUILD_XUVESSEL_MODEL_v1_0.py) | Unchanged |
| [PCM_PHASE2D0_XUVESSEL_BRATSMEN_PILOT_v1_1.py](../scripts/PCM_PHASE2D0_XUVESSEL_BRATSMEN_PILOT_v1_1.py) | Unchanged |
| [PCM_PHASE2D1_MONSALVES_VASCULAR_CONCORDANCE_v1_0.py](../scripts/PCM_PHASE2D1_MONSALVES_VASCULAR_CONCORDANCE_v1_0.py) | Unchanged |
| [PCM_PHASE2E1F_BATCH_v1_0.py](../scripts/PCM_PHASE2E1F_BATCH_v1_0.py) | Guarded |
| [PCM_PHASE2E1F_PILOT_SELECTION_v1_0.py](../scripts/PCM_PHASE2E1F_PILOT_SELECTION_v1_0.py) | Guarded |
| [PCM_PHASE2E1_SPATIAL_AUDIT_v1_0.py](../scripts/PCM_PHASE2E1_SPATIAL_AUDIT_v1_0.py) | Guarded |
| [PCM_PHASE2E2_LOCAL_AUDIT_v1_0.py](../scripts/PCM_PHASE2E2_LOCAL_AUDIT_v1_0.py) | Guarded |
| [PCM_PHASE2E3C_QC_LOCK_v1_0.py](../scripts/PCM_PHASE2E3C_QC_LOCK_v1_0.py) | Guarded |
| [PCM_PHASE2E3_TARGETED_QC_v1_0.py](../scripts/PCM_PHASE2E3_TARGETED_QC_v1_0.py) | Guarded |
| [PCM_PHASE2E4A_REFERENCE_GATE_v1_0.py](../scripts/PCM_PHASE2E4A_REFERENCE_GATE_v1_0.py) | Unchanged |
| [PCM_PHASE2E4A_REFERENCE_GATE_v1_1.py](../scripts/PCM_PHASE2E4A_REFERENCE_GATE_v1_1.py) | Unchanged |
| [PCM_PHASE2E4B_ATLAS_MRI_CONCORDANCE_v1_0.py](../scripts/PCM_PHASE2E4B_ATLAS_MRI_CONCORDANCE_v1_0.py) | Unchanged |
| [PCM_PHASE2E4B_ATLAS_MRI_CONCORDANCE_v1_1.py](../scripts/PCM_PHASE2E4B_ATLAS_MRI_CONCORDANCE_v1_1.py) | Unchanged |
| [PCM_PHASE2E4C_RECONSTRUCT_INPUTS_v1_0.py](../scripts/PCM_PHASE2E4C_RECONSTRUCT_INPUTS_v1_0.py) | Unchanged |
| [PCM_PHASE2E5A_EXPANSION_MANIFEST_v1_0.py](../scripts/PCM_PHASE2E5A_EXPANSION_MANIFEST_v1_0.py) | Unchanged |
| [PCM_PHASE2E5B_LOCAL_GATE_v1_0.py](../scripts/PCM_PHASE2E5B_LOCAL_GATE_v1_0.py) | Guarded |
| [PCM_PHASE2E6D4_QC_PANELS_v1_0.py](../scripts/PCM_PHASE2E6D4_QC_PANELS_v1_0.py) | Unchanged |
| [PCM_PHASE2E6E_LOCK.py](../scripts/PCM_PHASE2E6E_LOCK.py) | Unchanged |
| [PCM_PHASE2E7_INTEGRAL.py](../scripts/PCM_PHASE2E7_INTEGRAL.py) | Unchanged |
| [PCM_PHASE2E7_INTEGRAL_v1_1.py](../scripts/PCM_PHASE2E7_INTEGRAL_v1_1.py) | Unchanged |
| [PCM_PHASE2F_LATERALITY.py](../scripts/PCM_PHASE2F_LATERALITY.py) | Unchanged |
| [PHASE1B3C_UTSW_JACOBIAN_LOCALIZATION_v1_0.py](../scripts/PHASE1B3C_UTSW_JACOBIAN_LOCALIZATION_v1_0.py) | Unchanged |
| [PHASE1B3_TRANSFORM_VALIDATION_v1_0.py](../scripts/PHASE1B3_TRANSFORM_VALIDATION_v1_0.py) | Unchanged |

## Historical notebooks

| File | Repository copy |
|---|---|
| [PCM_PHASE2E1F_BATCH_v1_0.ipynb](../notebooks/PCM_PHASE2E1F_BATCH_v1_0.ipynb) | Guarded |
| [PCM_PHASE2E5B_GPU_BRIDGE_v1_0.ipynb](../notebooks/PCM_PHASE2E5B_GPU_BRIDGE_v1_0.ipynb) | Guarded |
| [PCM_PHASE2E5C_GPU_EXPANSION_AUTO_v1_0.ipynb](../notebooks/PCM_PHASE2E5C_GPU_EXPANSION_AUTO_v1_0.ipynb) | Guarded |
| [PCM_PHASE2E5C_GPU_EXPANSION_v1_0.ipynb](../notebooks/PCM_PHASE2E5C_GPU_EXPANSION_v1_0.ipynb) | Guarded |
| [PCM_PHASE2E5C_KAGGLE_BRIDGE_v1_0.ipynb](../notebooks/PCM_PHASE2E5C_KAGGLE_BRIDGE_v1_0.ipynb) | Guarded |

## Recovered final evidence extension

The candidate inventory above remains unchanged. For Phase 2F reruns, use the [byte-matched final executed script](../extensions/phase2f_final/PCM_PHASE2F_LATERALITY.py). See [evidence provenance](MANUSCRIPT_EVIDENCE.md) for source hashes and additional vascular summary files.
