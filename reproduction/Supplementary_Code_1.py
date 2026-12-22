"""Supplementary Code 1. Reproduce H4 from the saved forecasts and counts.

Use Python 3.11 or later with the standard library. Place the unmodified
Supplementary_Data_1.xlsx alongside this script. Run either identical copy.

    python Supplementary_Code_1.py
    python Supplementary_Code_1.txt

The script checks each data sheet against the SHA-256 digest of its source
CSV file after normalizing line endings to LF. It reads decimal values as
text until all checks pass. The calculation uses no images or network access.

Standard output contains JSON with the four H4 comparisons, zero weights
on the directional prior, top-20 inspections, a summary over inspection
budgets and five example budgets. Call run() to obtain all eligible budgets.
The script does not refit predictors or resample photographs.
"""
import csv
import hashlib
import io
import json
import math
import posixpath
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
N, K, R = 30000, 192, 32
MODELS = ("Bingham", "ACG")
FITS = [(m, b) for m in MODELS for b in range(R)]
RULES = ("B", "S0", "S1", "M0", "M1", "T0", "T1", "Tiso", "Tshift")
HASHES = {
    "counts.csv": "48a647dc1293b3a67bddf3b6cda5f4fc0b36e4c096a95b060dfcf9c7153b0eec",
    "forecasts.csv": "984ea5e9d2daf2730fe110a170118e921da44d0366f95d4b9fa6314424b62c68",
    "weights.csv": "2478889fd35e49b9c7dc240f30e6bfd66c9f6c38b041385dc71df5b2b116fdbf",
}


def _worksheet_csv(book, part, shared):
    """Rebuild the original comma-separated records without rounding."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    with book.open(part) as source:
        number = 0
        for _, row in ET.iterparse(source, events=("end",)):
            if row.tag.rsplit("}", 1)[-1] != "row":
                continue
            number += 1
            values = []
            for col, cell in enumerate(row.findall("{*}c")):
                ref = f"{chr(65 + col)}{number}"  # The widest sheet ends at L.
                if cell.get("r") != ref or cell.find("{*}f") is not None:
                    raise ValueError(f"Unexpected position or formula at {part} {ref}")
                kind = cell.get("t", "n")
                value = cell.findtext("{*}v")
                if kind == "s":
                    value = shared[int(value)]
                elif kind == "inlineStr":
                    value = "".join(cell.find("{*}is").itertext())
                elif kind not in ("str", "n") or value is None:
                    raise ValueError(f"Unexpected cell at {part} {ref}")
                values.append(value)
            writer.writerow(values)
            row.clear()
    return buffer.getvalue()


def _verified_inputs():
    """Check each complete data sheet before parsing any numeric input."""
    path = BASE / "Supplementary_Data_1.xlsx"
    if not path.is_file():
        raise FileNotFoundError(f"Place {path.name} in the same directory as this script.")
    content = {}
    with ZipFile(path) as book:
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.get("Id"): posixpath.join("xl", rel.get("Target")).lstrip("/")
                   for rel in rels if rel.get("Type", "").endswith("/worksheet")
                   and rel.get("TargetMode", "Internal") == "Internal"}
        rel_id = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        parts = {s.get("name"): targets[s.get(rel_id)] for s in sheets}
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            shared = ["".join(s.itertext()) for s in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        for name, digest in HASHES.items():
            sheet = name.removesuffix(".csv")
            if sheet not in parts:
                raise ValueError(f"Missing data sheet {sheet}")
            text = _worksheet_csv(book, parts[sheet], shared)
            if hashlib.sha256(text.encode("ascii")).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {sheet}. Restore the original workbook.")
            content[name] = text
    return content


def read_inputs():
    content = _verified_inputs()

    def rows(name):
        return csv.DictReader(io.StringIO(content[name]))

    events = list(rows("counts.csv"))
    counts = {v: [int(row[v]) for row in events] for v in ("V1", "V2")}
    q = {rule: {f: [None] * K for f in FITS} for rule in RULES}
    for row in rows("forecasts.csv"):
        fit = row["model"], int(row["block"])
        for rule in RULES:
            q[rule][fit][int(row["key"])] = float(row[rule])
    zero = {r: dict.fromkeys(MODELS, 0) for r in RULES}
    for row in rows("weights.csv"):
        terms = [float(row[t]) for t in ("prior", "empirical", "mean_other", "tail")]
        if min(terms) < 0 or abs(math.fsum(terms) - 1) > 1e-12:
            raise ValueError(f"Invalid mixture weights at {row['model']} block {row['block']}")
        zero[row["rule"]][row["model"]] += int(terms[0] == 0)
    return counts, q, zero


def losses(q, c, model):
    rates = [x / N for x in c]
    mse = {r: fmean((q[r][model, b][j] - rates[j])**2
                    for b in range(R) for j in range(K)) for r in RULES}
    mse["B0"] = fmean((0.001 - x)**2 for x in rates)
    gain = mse["B"] - mse["T1"]
    return dict(mse=mse, gain=gain, surplus=gain-1e-8, passed=gain > 1e-8,
                gain_percent_vs_B={r: 100 * (1 - loss/mse["B"]) for r, loss in mse.items()},
                scale_retained_percent=100 * (mse["B"] - mse["S1"]) / gain,
                T0_minus_T1=mse["T0"] - mse["T1"], S0_minus_S1=mse["S0"] - mse["S1"])


def audit(q, counts):
    order = {r: {f: sorted(range(K), key=lambda j: (-q[r][f][j], j)) for f in FITS}
             for r in ("B", "T1", "S1", "S0", "T0")}
    top20 = {}
    for rule, ranks in order.items():
        sets = {tuple(sorted(ids[:20])) for ids in ranks.values()}
        if len(sets) != 1:
            raise ValueError(f"Variable top-20 membership for {rule}")
        ids = sets.pop()
        top20[rule] = dict(
            keys=ids, totals={v: sum(c[j] for j in ids) for v, c in counts.items()},
            excess={v: sum(max(0, c[j]-30) for j in ids) for v, c in counts.items()},
            same_as_B=sum(set(ids) == set(order["B"][f][:20]) for f in FITS),
            mean_forecast_total=N*fmean(sum(q[rule][f][j] for j in ids) for f in FITS))

    budgets, ties = {}, []
    for k in range(1, K):
        if any(q[r][f][order[r][f][k-1]] == q[r][f][order[r][f][k]]
               for r in ("B", "T1") for f in FITS):
            ties.append(k)
            continue
        pair = {}
        for v, c in counts.items():
            differences, binary, augmented, own = [], [], [], []
            for f in FITS:
                ref, alt = order["B"][f][:k], order["T1"][f][:k]
                a, b = sum(c[j] for j in ref), sum(c[j] for j in alt)
                differences.append(b-a)
                binary.append((N * sum(q["B"][f][j] for j in ref) - a)**2)
                augmented.append((N * sum(q["T1"][f][j] for j in ref) - a)**2)
                own.append((N * sum(q["T1"][f][j] for j in alt) - b)**2)
            pair[v] = dict(mean_event_difference=fmean(differences),
                           rmse_B_on_B=math.sqrt(fmean(binary)),
                           rmse_T1_on_B=math.sqrt(fmean(augmented)),
                           rmse_T1_on_T1=math.sqrt(fmean(own)))
        budgets[k] = pair
    more = {k for k,p in budgets.items() if all(x["mean_event_difference"] > 0 for x in p.values())}
    summary = dict(excluded=ties, eligible=len(budgets), more_events_both=len(more))
    for target in ("B", "T1"):
        name = "rmse_T1_on_" + target
        lower = {k for k,p in budgets.items() if all(x[name] < x["rmse_B_on_B"] for x in p.values())}
        higher = {k for k,p in budgets.items() if all(x[name] > x["rmse_B_on_B"] for x in p.values())}
        summary[name] = dict(lower_both=len(lower), higher_both=len(higher),
                             lower_and_more_both=len(lower & more))
    return top20, summary, budgets


def run():
    counts, q, zero = read_inputs()
    cells = {f"{m}/{v}": losses(q, c, m) for m in MODELS for v,c in counts.items()}
    top, summary, budgets = audit(q, counts)
    return dict(margin=1e-8, H4=all(x["passed"] for x in cells.values()), cells=cells,
                zero_prior=zero, top20=top, inspection=summary, budgets=budgets)


if __name__ == "__main__":
    result = run()
    result["budgets"] = {k: result["budgets"][k] for k in (5, 10, 20, 25, 30)}
    print(json.dumps(result, indent=2, allow_nan=False))
