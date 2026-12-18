"""Render prompts/extract_claim.txt for corpus papers (placeholder substitution with str.replace - the template contains
JSON braces, so str.format must not be used). No model call. Writes dry/rendered_<tag>.jsonl with paper_id, prompt,
prompt sha256 and template sha256.
usage: python -I -B scripts/render_extraction_prompts.py <tag> [paper_id ...]   (from experiments/1_sequential_agent/health_survey/audit; default: all)
"""
import hashlib
import json
import sys

tpl = open("prompts/extract_claim.txt").read()
th = hashlib.sha256(tpl.encode()).hexdigest()
corpus = [json.loads(x) for x in open("corpus/nh_corpus.jsonl")]
ids = set(sys.argv[2:])
n = 0
with open(f"dry/rendered_{sys.argv[1]}.jsonl", "w") as f:
    for o in corpus:
        if ids and o["paper_id"] not in ids:
            continue
        p = tpl.replace("{paper_id}", o["paper_id"]).replace("{title}", o["title"]).replace("{abstract}", o["abstract"])
        assert "{abstract}" not in p and "{title}" not in p
        f.write(json.dumps({"paper_id": o["paper_id"], "prompt": p, "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(),
                            "template_sha256": th}) + "\n")
        n += 1
print("rendered", n, "template sha256", th[:12], "max prompt chars",
      max(len(json.loads(x)["prompt"]) for x in open(f"dry/rendered_{sys.argv[1]}.jsonl")))
