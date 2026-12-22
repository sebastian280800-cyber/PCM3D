# Reproduction guide

## Offline archive verification

Run commands from the directory containing the project README. Python 3.12 was used for the private package.

```bash
python3 -m pcm3d verify
python3 -m unittest discover -s demo -v
```

The verifier checks the versions in [files.json](../provenance/files.json) against the [source manifest](../provenance/source_manifest.json). It parses historical scripts and notebook cells without running them. It checks for embedded notebook output and known pilot identifier formats. It reads six tables and exercises the [reported identities](TABLES.md). It exits with a nonzero status if a check fails.

## CPU benchmark and report

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python -m unittest discover -s tests -v
python -m pcm3d all --out outputs
```

The lock records the clean verification environment on Linux. [Direct dependencies](../requirements.txt) are also listed for portability. A different platform may resolve different transitive dependencies. The historical inference environments have separate requirements. A GPU is unnecessary here.

| Output | How to use it |
|---|---|
| `phase2a_synthetic.csv` | Inspect all 63 historical model directions, including the seven canonical rows, on a synthetic 1 mm NIfTI grid. |
| `analytic_comparison.csv` | Compare 36 matched directions against exact ellipsoid boundaries. The two sweeps use different source centres. |
| `benchmark.json` | Check component size, translation, and maximum absolute depth and insert errors. |
| `measurements.png`, `measurements.pdf` | Regenerate the three descriptive panels from aggregate tables. |

Use `python -m pcm3d report` for figures alone or `python -m pcm3d benchmark` for the voxelized phantom. Both first run verification. Generated files of the same names in the output directory are replaced. Use a fresh output directory for comparisons.

### Numerical reference

The fixture writes a temporary NIfTI label map, then calls the unmodified Phase 2A component reconstruction and compares its mask against the v1.1 anatomical helper. The target spans 983 voxels. Translating the insert two grid cells along x gives a 2.000 mm centroid displacement.

| Measurement | Absolute error observed in the default fixture |
|---|---:|
| Maximum insert error for midpoint integration with exact endpoints, 0.25 mm step | 0.1874 mm |
| Maximum insert error with voxelized masks and the Phase 2A sampler | 0.5772 mm |
| Maximum depth error with voxelized masks and the Phase 2A sampler | 1.3960 mm |

The first line isolates integration error. The other two include discrete entry and contact detection on a 1 mm grid and use the original sampling code. These are regression values for this phantom. They are unsuitable as clinical tolerance limits. The CI tasks exercise only synthetic geometry, summary tables and repository checks.

## Recovering the original code locally

The unmodified candidate ZIP is the source of truth for private pilot identifiers. Keep it outside Git. To recover 30 original scripts and five original notebooks, supply its path and a new destination outside every Git working tree.

```bash
python3 -m pcm3d restore "$HOME/Downloads/PCM3D_release_candidate.zip" "$HOME/PCM3D-originals"
```

The restore command verifies the entire ZIP and every source file before writing. It extracts only the 35 source files. It neither executes them nor restores data, checkpoints or case lists outside the original sources. A previously populated destination is refused.

## Restricted historical rerun

Use a disposable copy of the authorized historical workspace. These commands are provided to document the interfaces. They require real upstream artifacts. Read the [scope and data requirements](RELEASE.md) before using them. Run each step separately and check its outputs before continuing.

- Phase 2A requires the Phase 1C cohort, definition JSON, binary brainstem and pontine masks, original segmentation paths, a reference T1c, stripped anatomy and a validated LPBA40 label map. Historical paths inside the JSON and CSV must resolve on the local machine.
- Phase 2E7 requires the exact QC lock, the 465 referenced masks, the original 9,828-row ray file, and the Phase 1C inputs. The SHA-256 checks require byte-identical inputs. Its output folder, working folder and output archive must be absent.
- Phase 2F requires the eligible cohort, Phase 2A ray file, normalized Phase 2B table, corrected Phase 2C1 vascular table and arterial channels in both spaces. It writes row-level data and packages its output directory. Start with a clean, isolated workspace.

```bash
# Set PCM_ROOT to the authorized research workspace before proceeding.
: "${PCM_ROOT:?Select the private project root}"
python scripts/PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py --project-root "$PCM_ROOT"
```

```bash
: "${PCM_ROOT:?Select the private project root}"
python scripts/PCM_PHASE2E7_INTEGRAL_v1_1.py \
  --root "$PCM_ROOT" \
  --original scripts/PCM_PHASE2A_CORRIDOR_MODEL_v1_0.py \
  --pilot-code scripts/PCM_PHASE2E4B_ATLAS_MRI_CONCORDANCE_v1_1.py \
  --package "$PCM_ROOT/phase2e7-rerun.zip"
```

```bash
: "${PCM_ROOT:?Select the private project root}"
python extensions/phase2f_final/PCM_PHASE2F_LATERALITY.py --root "$PCM_ROOT"
```

Do not run historical scripts with Python optimization flags. Some historical gates use assertions. The original scripts can download files, package outputs or write to external directories. The verification CLI never launches those entry points.

The final Phase 2F version was recovered from the executed results archive; the earlier candidate remains in the frozen inventory. See [manuscript evidence](MANUSCRIPT_EVIDENCE.md) for the correction and source hashes.
