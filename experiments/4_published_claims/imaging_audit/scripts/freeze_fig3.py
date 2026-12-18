#!/usr/bin/env python3
"""Freeze / verify the Fig 3 pre-specification (two stages, as amendment B):
  freeze_fig3.py             stage 1: provenance/prespecified_Fig3_DRAFT.txt -> prespecified_Fig3.txt + FROZEN line +
                             sha256 of every FILES entry (code, rules, dictionary, cut-offs, statistics)
  freeze_fig3.py --gold-final   after the check by rater 1 (and its adjudication, if any): GOLD-FINAL line + sha256 of every
                             GOLD entry (claim list, readings, records, source cohorts)
  verify(require_gold_final) used by build_tables.py --phase-d and run_audit.py --tables CONF: stops unless both
                             stages exist and every recorded hash matches the file on disk."""
import hashlib
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[1]
P3 = F3.parents[2]
DRAFT = F3 / "provenance/prespecified_Fig3_DRAFT.txt"
PRE = F3 / "provenance/prespecified_Fig3.txt"
REG = P3.parent / "shared/registry/role_registry.csv"
FILES = (sorted(str(p.relative_to(P3)) for p in (F3 / "scripts").rglob("*.py")) +
         sorted(str(p.relative_to(P3)) for p in (F3 / "scripts").rglob("*.sh")) +
         ["experiments/4_published_claims/imaging_audit/scripts/run_cpu.sbatch", "experiments/4_published_claims/imaging_audit/grammar/amyloid_cutoffs.json",
          "experiments/4_published_claims/imaging_audit/grammar/fig3_columns.json", "experiments/4_published_claims/imaging_audit/results/phaseB_sim.txt",
          "experiments/4_published_claims/imaging_audit/results/eligibility_D_summary.txt", "typed_falsification/scripts/typed_core.py",
          "typed_falsification/grammar/columns.json", "typed_falsification/grammar/polarity.json", "typed_falsification/grammar/subgroups.json",
          "experiments/4_published_claims/literature_typing/scripts/lit_gold.py", "experiments/4_published_claims/imaging_audit/provenance/BRIEF_label_adapters.md"])
GOLD = ["experiments/4_published_claims/imaging_audit/lit/t_claims.jsonl", "experiments/4_published_claims/imaging_audit/lit/t_claim_readings.jsonl", "experiments/4_published_claims/imaging_audit/lit/t_claim_records.jsonl",
        "experiments/4_published_claims/imaging_audit/lit/t_claims_sources.csv", "experiments/4_published_claims/imaging_audit/lit/source_cohorts.csv", "experiments/4_published_claims/imaging_audit/lit/cohort_evidence.jsonl",
        "experiments/4_published_claims/imaging_audit/lit/pmid_pmcid.json", "experiments/4_published_claims/literature_typing/lit/claims_test.jsonl", "experiments/4_published_claims/literature_typing/lit/claims_enriched.jsonl",
        "experiments/4_published_claims/literature_typing/lit/claims_fresh.jsonl"]


def sha(p):
    return hashlib.sha256((P3 / p).read_bytes()).hexdigest()


FROZEN_RE = re.compile(r"^FROZEN \d{4}-\d{2}-\d{2} ", re.M)        # line-anchored: the prereg text itself mentions
GOLD_RE = re.compile(r"^GOLD-FINAL \d{4}-\d{2}-\d{2} ", re.M)      # both words (bug found 2026-11-17, §12)


def stamp():
    return time.strftime("%Y-%m-%d %H:%M", time.localtime())


def freeze():
    assert not PRE.exists(), "already frozen"
    reg = hashlib.sha256(REG.read_bytes()).hexdigest()
    assert reg.startswith("85410cc26f4e7fa9"), "registry hash mismatch"
    lines = [DRAFT.read_text().rstrip("\n"), "", f"FROZEN {stamp()} (stage 1); registry sha256 {reg}", "FILES sha256:"]
    lines += [f"  {sha(f)}  {f}" for f in FILES]
    PRE.write_text("\n".join(lines) + "\n")
    print(f"frozen: {len(FILES)} files -> {PRE}")


def gold_final():
    txt = PRE.read_text()
    assert FROZEN_RE.search(txt) and not GOLD_RE.search(txt)
    lines = ["", f"GOLD-FINAL {stamp()}", "GOLD sha256:"] + [f"  {sha(f)}  {f}" for f in GOLD]
    PRE.write_text(txt + "\n".join(lines) + "\n")
    print(f"gold-final: {len(GOLD)} files")


def verify(require_gold_final=True):
    if not PRE.exists():
        raise SystemExit("Fig 3 prereg not frozen: phase D is not allowed")
    txt = PRE.read_text()
    if not FROZEN_RE.search(txt):
        raise SystemExit("Fig 3 prereg has no FROZEN line: phase D is not allowed")
    if require_gold_final and not GOLD_RE.search(txt):
        raise SystemExit("Fig 3 prereg has no GOLD-FINAL line (rater 1 check / adjudication pending): phase D not allowed")
    bad = []
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64 and all(c in "0123456789abcdef" for c in parts[0]):
            if not (P3 / parts[1]).exists() or sha(parts[1]) != parts[0]:
                bad.append(parts[1])
    if bad:
        raise SystemExit(f"frozen files changed: {bad}")
    return True


if __name__ == "__main__":
    if "--gold-final" in sys.argv:
        gold_final()
    elif "--verify" in sys.argv:
        print("verify:", verify(require_gold_final="--stage1" not in sys.argv))
    else:
        freeze()
