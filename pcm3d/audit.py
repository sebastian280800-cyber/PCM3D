"""Offline integrity and cross-table checks, using only the standard library."""

import csv
import json
import math
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from . import ROOT

SIZES = {
    "laterality_counts": 6,
    "arterial_symmetry": 72,
    "registration_symmetry_effect": 12,
    "exploratory_paired_tests": 46,
    "descriptive_summary": 386,
    "paired_corridor_contrasts": 2160,
}
CASE = re.compile(r"(?<![.\w])0\d{4}(?!\w)|BraTS-MEN-\d+-\d+")
MANIFEST = ROOT / "provenance/files.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files(root=ROOT):
    inventory = json.loads((root / "provenance/files.json").read_text())
    originals = json.loads((root / "provenance/source_manifest.json").read_text())
    records = inventory["files"]
    paths = {r["path"] for r in records}
    expected = {
        p.relative_to(root).as_posix()
        for d in ("scripts", "notebooks", "results")
        for p in (root / d).rglob("*")
        if p.is_file()
        and not set(p.parts).intersection(
            {"__pycache__", ".ipynb_checkpoints", ".DS_Store"}
        )
    }
    require(
        len(records) == len(paths) == 41 and paths == expected,
        "Archive inventory mismatch",
    )
    old = {r["file"]: r["sha256"] for r in originals}
    require(
        len(old) == 30 and set(old) == {f for f in paths if f.endswith(".py")},
        "Script inventory",
    )
    for item in records:
        path = item["path"]
        p = root / path
        raw = p.read_bytes()
        require(
            not p.is_symlink() and sha256(raw).hexdigest() == item["repository"],
            f"Changed file {path}",
        )
        if path in old:
            require(old[path] == item["original"], f"Source hash disagreement {path}")
        text = raw.decode("utf-8")
        reference = item["mode"] == "reference"
        require(
            reference == (item["original"] != item["repository"]),
            f"Mode mismatch {path}",
        )
        if path.endswith(".csv"):
            require(
                not reference and not re.search(r"BraTS-MEN-\d+", text),
                f"Unexpected table {path}",
            )
            continue
        require(not CASE.search(text), f"Possible case identifier in {path}")
        if reference:
            require(
                "raise RuntimeError" in text and "LOCAL_" in text,
                f"Missing guard {path}",
            )
        if path.endswith(".py"):
            compile(text, path, "exec")
        else:
            nb = json.loads(text)
            require(nb["nbformat"] == 4, f"Notebook format {path}")
            for cell in nb["cells"]:
                require(
                    not cell.get("outputs") and not cell.get("attachments"),
                    f"Embedded output {path}",
                )
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), path, "exec")
    return {
        "archived_files": len(records),
        "original_script_hashes": len(old),
        "guarded_copies": sum(r["mode"] == "reference" for r in records),
    }


def restore(archive, dest):
    """Restore original code only to a new, non-Git directory after digest verification."""
    dest = Path(dest).expanduser().resolve()
    require(not dest.exists(), "Choose a new output directory")
    require(
        not dest.is_relative_to(ROOT)
        and not any((p / ".git").exists() for p in dest.parents),
        "Keep original code outside version control",
    )
    meta = json.loads(MANIFEST.read_text())
    require(
        sha256(Path(archive).read_bytes()).hexdigest() == meta["archive_sha256"],
        "Wrong input ZIP",
    )
    files = {}
    with ZipFile(archive) as z:
        for r in meta["files"]:
            path = r["path"]
            if not re.fullmatch(r"(scripts|notebooks)/[a-zA-Z0-9_]+\.(py|ipynb)", path):
                continue
            data = z.read(path)
            require(
                sha256(data).hexdigest() == r["original"], f"Source mismatch {path}"
            )
            files[path] = data
    require(len(files) == 35, "Incomplete code archive")
    dest.mkdir(parents=True, mode=0o700)
    for name, data in files.items():
        p = dest / name
        p.parent.mkdir(exist_ok=True)
        with p.open("xb") as f:
            f.write(data)
    return {"private_originals_restored": len(files)}


def rows(name, root=ROOT):
    with (root / "results" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    require(len(table) == SIZES[name], f"Row count {name}")
    return table


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=2e-11, abs_tol=1e-12)


def check_holm(table, fields):
    families = defaultdict(list)
    for r in table:
        families[tuple(r[f] for f in fields)].append(r)
    for label, group in families.items():
        running = 0.0
        for i, row in enumerate(sorted(group, key=lambda r: float(r["p"]))):
            raw, adj = float(row["p"]), float(row["p_holm"])
            require(0 <= raw <= adj <= 1, f"Invalid p value in {label}")
            running = min(1.0, max(running, raw * (len(group) - i)))
            require(
                math.isclose(running, adj, rel_tol=2e-11, abs_tol=1e-300),
                f"Holm correction mismatch in {label}",
            )
    return len(families)


def check_symmetry(arterial, effects):
    index = {}
    for row in arterial:
        key = (
            row["space"],
            row["artery"],
            float(row["threshold"]),
            float(row["plane_shift_mm"]),
        )
        require(
            key not in index and 0 <= float(row["dice"]) <= 1,
            "Duplicate or invalid symmetry",
        )
        a, b = float(row["right_mm3"]), float(row["left_mm3"])
        require(
            a + b > 0 and close(row["volume_asymmetry"], (a - b) / (a + b)),
            "Volume asymmetry",
        )
        index[key] = row
    expected = {
        (a, t) for a in ("ICA", "PCA", "PCoA", "VA") for t in (0.05, 0.10, 0.20)
    }
    require(
        set(index)
        == {
            (s, a, t, h)
            for s in ("MNI", "SRI24")
            for a, t in expected
            for h in (-2, 0, 2)
        },
        "Arterial grid",
    )
    require(
        {(r["artery"], float(r["threshold"])) for r in effects} == expected,
        "Effect coverage",
    )
    for row in effects:
        for space in ("MNI", "SRI24"):
            src = index[space, row["artery"], float(row["threshold"]), 0]
            for col in ("dice", "volume_asymmetry"):
                require(
                    close(src[col], row[col + "_" + space]), f"Wrong zero-shift {col}"
                )
        require(
            close(
                row["dice_change"], float(row["dice_SRI24"]) - float(row["dice_MNI"])
            ),
            "Dice change mismatch",
        )


def audit(root=ROOT):
    result = verify_files(root)
    tables = {k: rows(k, root) for k in SIZES}
    counts = {r["cohort"]: r for r in tables["laterality_counts"]}
    for r in counts.values():
        require(
            sum(int(r[c]) for c in ("left", "right", "midline")) == int(r["n"]),
            "Laterality totals",
        )
        require(
            0 < int(r["subject_proxies"]) <= int(r["cases"]) <= int(r["n"]),
            "Unit counts",
        )
    eligible = counts["eligible"]
    require((int(eligible["n"]), int(eligible["cases"])) == (156, 155), "Cohort")
    contrasts = tables["paired_corridor_contrasts"]
    keys = set()
    for r in contrasts:
        k = tuple(
            r[c]
            for c in (
                "cohort",
                "stratum",
                "family",
                "metric",
                "artery_role",
                "threshold",
            )
        )
        require(k not in keys, "Duplicate contrast")
        keys.add(k)
        denomination = {"ALL": "n", "LEFT": "left", "RIGHT": "right"}[r["stratum"]]
        require(r["n"] == counts[r["cohort"]][denomination], "Contrast denominator")
        if r["stratum"] == "ALL":
            require(
                r["subject_proxies"] == counts[r["cohort"]]["subject_proxies"],
                "Proxy denominator",
            )
    paired = tables["exploratory_paired_tests"]
    n1 = check_holm(paired, ["dataset", "subset"])
    n2 = check_holm(contrasts, ["cohort", "stratum"])
    require((n1, n2) == (4, 12), "Family counts")
    check_symmetry(tables["arterial_symmetry"], tables["registration_symmetry_effect"])
    summary = tables["descriptive_summary"]
    for r in summary:
        q = [float(r[c]) for c in ("minimum", "q1", "median", "q3", "maximum")]
        require(all(map(math.isfinite, q)) and q == sorted(q), "Invalid quantiles")
        require(0 < int(r["n_cases"]) <= int(r["n"]), "Invalid case counts")
    valid_rays = sum(
        int(r["n"])
        for r in summary
        if r["mode"] == "all_variants"
        and r["subset"] == "expanded"
        and "fourth_ventricle" in r["group"]
        and r["metric"] == "mri_intersection_mm"
    )
    require(valid_rays == 9789, "Successful ray count")
    return dict(
        result,
        rows=sum(SIZES.values()),
        holm_values=len(paired) + len(contrasts),
        families=n1 + n2,
        zero_shift_comparisons=12,
        successful_rays=valid_rays,
        eligible_lesions=int(eligible["n"]),
        cases=int(eligible["cases"]),
        complete_lesions=int(counts["complete"]["n"]),
    )
