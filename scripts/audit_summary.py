import os, csv, statistics
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(BASE, "data", "supplementary_coding_audit_45.csv"), encoding="utf-8")))
assert len(rows) == 45

print("Total studies:", len(rows))
print("Primary modalities:", dict(Counter(r["primary_modality"] for r in rows)))
print("Issue years:", sorted(Counter(int(r["year"]) for r in rows).items()))
print("Interventions:", sum(int(r["is_intervention"]) for r in rows))
print("Participant cohort regions:", dict(Counter(r["cohort_region"] for r in rows)))
print("First-author regions:", dict(Counter(r["author_region"] for r in rows)))
print("Shared cohorts:", dict(Counter(r["cohort_id"] for r in rows)))

n_asd = [int(r["n_asd"]) for r in rows]
print(f"Raw n_ASD: range={min(n_asd)}-{max(n_asd)}, median={statistics.median(n_asd)}")

for label, col in [
    ("Sampling rate (fs)", "flag_fs"), ("Artifact handling", "flag_art"),
    ("Reference electrode", "flag_ref"), ("Channel count", "flag_ch"),
    ("Recording state (EO/EC)", "flag_state"), ("Sex / female count", "flag_sex"),
    ("MCC / FDR / perm.", "flag_mcc"), ("Epilepsy screened/noted", "flag_epi"),
    ("Effect size reported", "flag_eff"),
]:
    c = sum(1 for r in rows if r[col] == "True")
    print(f"  {label:24s}: {c:2d}/45 ({100*c/45:5.1f}%)")

for col in ["med_tier", "id_mv_tier", "emg_tier"]:
    print(f"  {col:12s}:", dict(Counter(r[col] for r in rows)))
