#!/usr/bin/env python3
"""Freeze the external-validity prereg: copy the draft, append the given section files, then the FROZEN line with
sha256 (first 16 hex) of every input artifact. usage: freeze_prereg.py <section.txt> [...]
       freeze_prereg.py --gold-final <sec_CHECK.txt>   (append §CHECK + GOLD-FINAL hashes of the gold files, before scoring)"""
import hashlib
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
FILES = [ROOT / p for p in (
    "lit/frame.json", "lit/sample.json", "lit/abstracts.jsonl", "lit/enriched_frame.json", "lit/abstracts_enriched.jsonl",
    "lit/enriched_probe.json", "lit/GUIDELINE_v0.md", "lit/GUIDELINE_v1_frozen_20261116.md", "lit/GUIDELINE_v1.md",
    "lit/claims_dev.jsonl", "lit/claims_test.jsonl", "lit/claims_enriched.jsonl", "lit/no_claim_test.txt",
    "lit/no_claim_enriched.txt", "lit/enriched_cut.json", "para/sources.jsonl", "para/paraphrases.jsonl",
    "prompts/system_A1s.txt", "units/L_test.jsonl", "units/P.jsonl", "units/smoke_L.jsonl", "units/smoke_P.jsonl",
    "serving/ext_worker.sh", "scripts/fetch_pubmed.py", "scripts/fetch_enriched.py", "scripts/lit_view.py",
    "scripts/lit_gold.py", "scripts/assemble_claims.py", "scripts/apply_adjudication.py", "scripts/select_para_sources.py",
    "scripts/write_paraphrases.py", "scripts/build_units.py", "scripts/ext_client.py", "scripts/exec_P.py",
    "scripts/analyze_ext.py", "scripts/a1s_dev.py", "scripts/make_check_form.py", "scripts/run_cpu.sbatch")] + \
    [FT / p for p in ("grammar/polarity.json", "grammar/columns.json", "grammar/subgroups.json", "prompts/system_A1.txt",
                      "prompts/system_A2.txt", "scripts/typed_core.py", "scripts/typed_client.py", "scripts/score_typing.py",
                      "serving/typed_worker.sh", "units/units.jsonl", "dev/dev_units.jsonl")]


GOLD = [ROOT / p for p in ("gold/contested.json", "scripts/apply_adjudication.py", "lit/claims_test.jsonl", "lit/claims_enriched.jsonl", "lit/enriched_cut.json", "lit/GUIDELINE_v1.md",
                            "para/sources.jsonl", "para/paraphrases.jsonl", "units/L_test.jsonl", "units/P.jsonl",
                            "scripts/lit_gold.py", "scripts/analyze_ext.py", "scripts/exec_P.py")]


def gold_final(sec):
    out = ROOT / "provenance/prespecified_Fig2_external.txt"
    txt = out.read_text()
    assert "\nFROZEN 2" in txt and "\nGOLD-FINAL 2" not in txt, "stage-1 freeze missing or gold already final"
    txt += "\n" + Path(sec).read_text()
    txt += f"\nGOLD-FINAL {datetime.now().strftime('%Y-%m-%d %H:%M')} (before any scoring). FILES (sha256, first 16 hex):\n"
    for f in GOLD:
        txt += f"  {str(f.relative_to(ROOT.parents[2])):58s} {hashlib.sha256(f.read_bytes()).hexdigest()[:16]}\n"
    out.write_text(txt)
    print(f"appended GOLD-FINAL to {out.name}")


def main():
    if sys.argv[1:2] == ["--gold-final"]:
        return gold_final(sys.argv[2])
    out = ROOT / "provenance/prespecified_Fig2_external.txt"
    assert not out.exists(), "already frozen"
    txt = (ROOT / "provenance/prespecified_Fig2_external_DRAFT.txt").read_text()
    for s in sys.argv[1:]:
        txt += "\n" + Path(s).read_text()
    txt += f"\nFROZEN {datetime.now().strftime('%Y-%m-%d %H:%M')}. FILES (sha256, first 16 hex):\n"
    for f in FILES:
        h = hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f.exists() else "MISSING"
        txt += f"  {str(f.relative_to(ROOT.parents[2])):58s} {h}\n"
    reg = Path("<REGISTRY>/role_registry.csv")
    txt += f"  registry role_registry.csv sha256 {hashlib.sha256(reg.read_bytes()).hexdigest()[:16]}... (expected 85410cc26f4e7fa9)\n"
    out.write_text(txt)
    print(f"wrote {out.name}; missing: {[str(f.name) for f in FILES if not f.exists()]}")


if __name__ == "__main__":
    main()
