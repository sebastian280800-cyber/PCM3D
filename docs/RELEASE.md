# Research access and release status

This private research snapshot preserves the submitted aggregate exports and reviewable code. The earlier candidate records that redistribution and licensing await author review. No open-source license has been assigned. Unpublished numbers, source files and commit history must stay private pending that review.

## Material outside this repository

| Component | Required for the historical run |
|---|---|
| BraTS-MEN | Authorized training images, core labels, case inventory, image geometry and exact cohort metadata |
| SRI24 and LPBA40 | Atlas anatomy, discrete labels, derived masks and original registration evidence |
| Vascular comparison | Original probability channels and transforms, corrected Phase 2C1 measurements, Xuvessel-Net assets, nnU-Net configuration and checkpoints |
| TumorSynth | Approved input images, weights, inference environment, mask files and QC decisions |
| Statistics | Historical lesion-level and ray-level paired values for rebuilding tests and effect distributions |

Obtain materials from the original custodians under the applicable terms. The supplied snapshot does not establish permission to redistribute any of these assets. Treat checkpoints and executable notebooks as trusted-source inputs only. The historical checkpoint reconstruction script uses full deserialization. Inspect hard-coded cloud destinations and the historical spelling of the Scrips directory before any rerun.

## What remains open

- Recover the actual Phase 2B and corrected Phase 2C1 generating scripts, the rest of the expansion/QC chain and original figure code. The Phase 2F consumer does not reconstruct those inputs.
- Reproduce the imaging pipeline with authorized data and record exact transforms, model releases, dependency locks, QC exclusions and output hashes. The CPU environment here covers verification only.
- Reconcile subject prefixes with a verified subject key if available. Preserve the distinction between lesions, cases and individuals.
- Complete source, third-party rights, data-use, authorship and journal review before sharing. Prepare a clean release tree from approved items. Do not change the visibility of this archive to distribute the synthetic example.

## Provenance and restricted identifiers

The [original manifest](../provenance/source_manifest.json) covers 30 scripts. The [extended inventory](../provenance/files.json) also records five notebooks, six tables, the supplied ZIP checksum and separate hashes of the copies in this repository.

Seven scripts and all five historical notebooks contained full or split pilot codes. Guarded copies replace them with local aliases and stop immediately. Original source and file hashes are retained for provenance. This transformation reduces exposure but cannot establish de-identification or release clearance. Restore the untouched originals outside Git when independently authorized. The remaining 23 scripts and all six CSV tables are byte-identical.

The public educational example contains only a new geometric phantom, independent code, a diagram and synthetic measurements. It contains no historical source, study table, QC decision, checkpoint or patient image.
