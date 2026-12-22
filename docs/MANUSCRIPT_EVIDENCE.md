# Manuscript evidence supplement

This extension records final outputs recovered from the study evidence archives. The original candidate inventory remains frozen, with guarded historical copies unchanged. The extension is not included in the 41-file archive verifier; the source digests below identify the recovered additions.

## Final Phase 2F script

Use [the final executed version](../extensions/phase2f_final/PCM_PHASE2F_LATERALITY.py) for the arterial symmetry and laterality analysis, not the earlier candidate copy. The final script checks finite probability values within the recorded numerical tolerance (minimum -0.025, maximum 1.00001), reports negative voxel counts and clips arrays to [0,1] in memory before reflection. It does not edit original atlas files. This numerical correction does not establish anatomical registration accuracy.

The final results archive contains 156 eligible lesions (78 left, 78 right), 152 complete canonical lesions (76 left, 76 right), and 140 complete lesions with absolute lateral offset >=5 mm (68 left, 72 right). These are lesion counts, not unique patient counts. Mirrored Dice contrasts depend on coordinate system, resampling and the reference plane. They do not establish biological asymmetry.

## MRI-derived vascular comparison

[Aggregate summary](../extensions/phase2d1/phase2d1_monsalves_summary.json) and [proximity agreement table](../extensions/phase2d1/phase2d1_monsalves_proximity_agreement.csv) are exact copies of the Phase 2D1 exports recovered from Phase 2G evidence.

The final QC lock records 144 ACCEPT, 6 ACCEPT_WITH_CAUTION and 6 MISSING_VASCULAR_DATA among 156 lesions. Thus 150 lesions have usable paired finite distances. The counts describe technical usability, not diagnostic accuracy.

Xuvessel was run on contrast-enhanced T1 MRI using an nnU-Net v2 3d_fullres configuration, nnUNetTrainer and a single MR channel. Labels 1-6 were combined as a foreground vascular surrogate; vessel-specific anatomical labels were not assigned. No angiographic reference or validated separation of enhancing tumor from vessels was established in this cohort. See the [historical inference and comparison scripts](../scripts/).

At an atlas probability threshold of 0.10, the median (Q1, Q3) distance was 0 (0, 0) mm for the atlas and 1.00 (0, 4.12) mm for MRI-derived masks. Spearman rho was 0.134 (p=0.101); the paired Wilcoxon p value was 6.56e-13. Agreement at zero distance was 49.33%. The discordance limits the use of atlas distances as individualized vascular measurements; neither method is angiographic ground truth.

## Source provenance (SHA-256)

| Archive or recovered file | SHA-256 |
|---|---|
| PCM_PHASE2F_FINAL_RESULTS.zip | c7ec49b2407c8c29289c5e9a4636c454562a0ae674cb8dc98496b96fbcd80ff1 |
| extensions/phase2f_final/PCM_PHASE2F_LATERALITY.py | 78ef344367c99122f746a7e7f2eba0f0ea9e4f4cfe8bfadd7565490198984558 |
| PCM_PHASE2G_XUVESSEL_EVIDENCE.zip | 7920aa481c0e7db867727877908ba9ad1c8e27183a303742e2b4f2f67d641901 |
| extensions/phase2d1/phase2d1_monsalves_proximity_agreement.csv | 32e71edb9313259714f9636a718c2a51aeabf8b528765e6f6acddd81a7dc9d1c |
| extensions/phase2d1/phase2d1_monsalves_summary.json | 7175444f90051cb852349a776eb4cd695900c0187ff34de67f66320d881a3902 |

The recovered file blobs were matched to the final evidence files by Git SHA-1 as well. No patient-level rows, masks, checkpoints, external software environment or raw scans were added.

## Availability boundary

The private repository is a reviewable research snapshot, not yet an openly licensed, full end-to-end release. The synthetic verification and aggregate table checks are distinct from the historical clinical-image workflow. Upstream Phase 2B/2C generators and original figure-generation code remain incomplete. Before submission, resolve access for editors and reviewers, license and redistribution clearance, and the precise manuscript availability wording. Do not switch the private archive to public without the review described in [RELEASE.md](RELEASE.md).
