# PCM3D | Skull base corridor geometry

**How much do the measurements along a fixed ray change when the anatomical mask changes?** PCM3D measures straight lines to a lesion in a common coordinate system. The research workflow compares atlas structures with MRI-derived masks and examines laterality in a petroclival-region imaging cohort.

[Research notebook](PCM3D.ipynb) · [Methods](docs/METHODS.md) · [Reproduction guide](docs/REPRODUCTION.md) · [Table dictionary](docs/TABLES.md) · [Code inventory](docs/INVENTORY.md) · [Synthetic example](demo/README.md)

> **Private research candidate.** The cohort is defined by an imaging phenotype. Dural attachment, operative access, instrument movement and clinical risk are outside this model. Keep the study archive and its history private.

![Atlas and MRI overlap, mirrored arterial overlap and paired modeled depths](docs/figures/measurements.png)

**Reading the panels.** A uses structure-specific case counts. B compares arterial probability channels across coordinate systems. C shows medians of within-lesion differences, with interquartile ranges. The three panels use different units of observation.

## Start here

From the project root, verify the archive and the supplied aggregate tables with Python 3.12. This first command uses the standard library and reads no external data.

```bash
python3 -m pcm3d verify
```

To exercise the original geometry routines on a digital phantom and recreate the figure, use a CPU environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pcm3d all
```

Alternatively, open [PCM3D.ipynb](PCM3D.ipynb) in a Jupyter kernel with the CPU packages installed. Keep the executed notebook private.

The command-line run writes two CSV files, a JSON summary, and the figure in PNG and PDF to `outputs/`. No GPU, patient images, network downloads or model weights are needed after installation. [Inspect the output definitions and tests](docs/REPRODUCTION.md).

## What can be reproduced here?

| Component | Evidence in this snapshot | Boundary |
|---|---|---|
| Source history | 30 scripts and five original notebook entries covered by SHA-256 | Seven scripts and five notebooks have guarded copies with pilot identifiers removed. The original ZIP restores those files locally. |
| Corridor geometry | Original Phase 2A functions on a synthetic NIfTI target, 7 canonical and 56 perturbed directions | Data from the historical cohort are absent. |
| Anatomical comparison | Original Phase 2E4B v1.1 component and translation checks | No external segmentation model is run. |
| Statistical audit | Six aggregate tables, 2,682 rows, 2,206 Holm adjustments and 12 zero-shift contrasts | Raw paired observations are required to re-estimate unadjusted tests. |
| Rendering | New figures from the supplied summaries | Original manuscript plotting code is incomplete. |

## Study denominators

| Selection | Lesions | Cases | Identifier prefixes |
|---|---:|---:|---:|
| Eligible | 156 | 155 | 140 |
| Complete canonical set | 152 | 151 | 136 |
| Absolute offset ≥5 mm, complete | 140 | 139 | 124 |
| One lesion per prefix, complete | 136 | 136 | 136 |
| Both restrictions | 124 | 124 | 124 |

The original grid specifies 9,828 rays. The supplied expanded fourth-ventricle summaries account for 9,789 successful measurements. The difference is 39 rays. Identifier prefixes are proxies for sensitivity analyses, not verified unique patients. [Source counts](results/laterality_counts.csv)

## Repository map

| Location | Purpose |
|---|---|
| [pcm3d](pcm3d/) | Offline verification, synthetic NIfTI comparison and plotting |
| [demo](demo/) | Independent, analytic benchmark with a notebook and no research inputs |
| [scripts](scripts/) and [notebooks](notebooks/) | Versioned historical implementations and guarded reference copies |
| [results](results/) | The six supplied aggregate tables, byte-preserved |
| [provenance](provenance/) | Original source manifest plus source and repository digests |
| [tests](tests/) | Integrity, known-answer, error handling and rendering tests |

The complete imaging pipeline requires private inputs, original software environments and missing upstream stages. See [data access and release conditions](docs/RELEASE.md) before changing visibility or running a historical script. [Citation status](CITATION.md)

## Final manuscript evidence

See [the evidence supplement](docs/MANUSCRIPT_EVIDENCE.md) for the recovered final Phase 2F implementation and byte-preserved Phase 2D1 vascular summary exports. These additions are separate from the frozen 41-file candidate inventory.
