#!/usr/bin/env python3
"""Freeze the A1c prereg (amendment B): copy provenance/prespecified_A1c_DRAFT.txt, append the given section files, then
the FROZEN line with sha256 (first 16 hex) of every input artifact.
usage: freeze_a1c.py <section.txt> [...]
       freeze_a1c.py --gold-final <sec_CHECK_F.txt>   (append §CHECK-F + GOLD-FINAL hashes, before scoring)"""
import hashlib
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
OUT = ROOT / "provenance/prespecified_A1c.txt"
FILES = [ROOT / p for p in (
    "prompts/system_A1c.txt", "prompts/codebook_A1c_block.txt", "scripts/a1c_client.py", "serving/a1c_worker.sh",
    "serving/ext_worker.sh", "scripts/ext_client.py", "scripts/lit_gold.py", "scripts/assemble_claims.py",
    "scripts/assemble_fresh.py", "scripts/build_units_fresh.py", "scripts/a1c_derive.py", "scripts/exec_P.py",
    "scripts/analyze_ext.py", "scripts/analyze_a1c.py", "scripts/fetch_enriched.py", "scripts/lit_view.py",
    "lit/enriched_frame.json", "lit/abstracts_enriched.jsonl", "lit/GUIDELINE_v1.md", "lit/claims_fresh.jsonl",
    "lit/no_claim_fresh.txt", "lit/claims_test.jsonl", "lit/claims_enriched.jsonl", "units/F.jsonl", "units/L_test.jsonl",
    "units/P.jsonl", "units/L_dev.jsonl", "units/ctl_dev.jsonl", "serving/submit_a1c.sh", "scripts/make_blind_F.py",
    "scripts/check_blind_F.py", "scripts/agree_blind_F.py", "scripts/make_check_form.py", "provenance/sec_SMOKE_A1c.txt")] + \
    sorted((ROOT / "lit/batches_wave3").glob("*.jsonl")) + \
    [ROOT / f"lit/batches/enriched_{a:03d}_{a + 49:03d}.jsonl" for a in (751, 801, 851, 901, 951)] + \
    [FT / p for p in ("grammar/polarity.json", "grammar/columns.json", "grammar/subgroups.json", "prompts/system_A1.txt",
                      "scripts/typed_core.py", "scripts/typed_client.py", "scripts/score_typing.py")]
GOLD = [ROOT / p for p in ("lit/claims_fresh.jsonl", "scripts/apply_check_F.py", "results/blindF_disagreements.md", "provenance/_KEY_blind_F.json", "results/blindF_agreement.txt", "units/F.jsonl", "gold/contested_fresh.json", "lit/GUIDELINE_v1.md",
                           "scripts/lit_gold.py", "scripts/analyze_a1c.py", "scripts/a1c_derive.py", "scripts/exec_P.py")]


def h(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f.exists() else "MISSING"


def gold_final(sec):
    txt = OUT.read_text()
    assert "\nFROZEN 2" in txt and "\nGOLD-FINAL 2" not in txt, "stage-1 freeze missing or gold already final"
    txt += "\n" + Path(sec).read_text()
    txt += f"\nGOLD-FINAL {datetime.now().strftime('%Y-%m-%d %H:%M')} (before any scoring). FILES (sha256, first 16 hex):\n"
    txt += "".join(f"  {str(f.relative_to(ROOT.parents[2])):58s} {h(f)}\n" for f in GOLD + sorted((ROOT / 'gold/blind_F').glob('*')))
    OUT.write_text(txt)
    print(f"appended GOLD-FINAL to {OUT.name}")


def main():
    if sys.argv[1:2] == ["--gold-final"]:
        return gold_final(sys.argv[2])
    assert not OUT.exists(), "already frozen"
    txt = (ROOT / "provenance/prespecified_A1c_DRAFT.txt").read_text()
    for s in sys.argv[1:]:
        txt += "\n" + Path(s).read_text()
    txt += f"\nFROZEN {datetime.now().strftime('%Y-%m-%d %H:%M')}. FILES (sha256, first 16 hex):\n"
    txt += "".join(f"  {str(f.relative_to(ROOT.parents[2])):58s} {h(f)}\n" for f in FILES)
    reg = Path("<REGISTRY>/role_registry.csv")
    txt += f"  registry role_registry.csv sha256 {hashlib.sha256(reg.read_bytes()).hexdigest()[:16]}... (expected 85410cc26f4e7fa9)\n"
    OUT.write_text(txt)
    print(f"wrote {OUT.name}; missing: {[f.name for f in FILES if not f.exists()]}")


if __name__ == "__main__":
    main()
