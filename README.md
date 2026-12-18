# Typed falsification

Code, benchmark and results for the manuscript
**"Separating claim interpretation from statistical testing in AI agents for scientific verification"**.

An AI agent that is asked to verify a scientific claim on data can run a sound analysis of the wrong hypothesis: asked
whether one association is stronger than another, it may test only one of them. A check on shuffled data does not reveal
this, because shuffling removes the association that makes the wrong test convincing. Typed falsification separates the
two steps. A language model reads the claim and the data dictionary, never the data, and writes a short typed record of
what is compared, in which direction, in whom and with which adjustments. Fixed code compiles the record into one
statistical test.

```
claim + data dictionary ──► language model ──► typed record ──► fixed code ──► one test ──► decision
                             (sees no data)     (can be checked     (compiler)
                                                 before any test)
```

## Main result

With one language model (Qwen3.8-27B) on the same 600 false and 232 true claims of the four fields:

| Approach | False claims supported | True claims detected |
|---|---|---|
| Reference tests | 48 (8.0%) | 232 (100%) |
| Sequential agent (POPPER) | 231 (38.5%) | 107 (46.1%) |
| Data Interpreter | 208 (34.7%) | 93 (40.1%) |
| BioDSA agent | 51 (8.5%) | 223 (96.1%) |
| One-shot agent | 51 (8.5%) | 224 (96.6%) |
| **Typed falsification** | **55 (9.2%)** | **220 (94.8%)** |

The false claims are false although a simpler version of each is true (the adjustment, the comparison or the subgroup is
what makes them false). Across the models that ran both approaches, false support varied less with typed falsification
than with the one-shot agent in every field. The decision of every approach on every claim is in
`experiments/2_other_agents_and_models/agent_frameworks/results/S2_decisions_q38.csv`.

## Start here

| You want to | Go to |
|---|---|
| read or use the method: grammar, prompts and the compiler | [`typed_falsification/`](typed_falsification/) |
| test an agent of your own on claims with known truth | [`structnull/`](structnull/) |
| see how a figure or a table of the paper was made | [`paper/`](paper/) |
| look at one experiment: code, units and result tables | [`experiments/`](experiments/) |
| read the analysis plans and the notes on this release | [`docs/`](docs/) |

## Quick start

```bash
pip install numpy pandas scipy statsmodels

# compile a typed record and run its test on the public synthetic imaging table
python typed_falsification/quickstart.py

# score an agent on the StructNull benchmark (a CSV with one verdict per task)
python structnull/score_structnull.py --verdicts my_agent.csv

# check that the released baselines reproduce the numbers of the paper
python structnull/tests/test_score.py
```

The quick start needs no cohort data and no language model. It takes the regional comparison used as the running
example of the paper, compiles the record into a contrast of two coefficients in one model, runs it, and shows that the
record of the reversed sentence compiles to the opposite contrast.

## What is in the repository

```
typed_falsification/     the method
    grammar/                 claim types, columns, subgroups and the polarity table
    prompts/                 the system prompts given to the language model
    scripts/typed_core.py    validation of a record, compilation to one test, execution
    scripts/typed_client.py  the single model call that writes the record
    units/, gold/, results/  the 1,022 imaging tasks, their reference records and the records of every model
structnull/              the benchmark
    tasks.csv                what an agent under test receives (claim, dataset, significance level)
    manifest.csv             the answer key: truth by construction and the decision of the reference test
    score_structnull.py      scorer for any agent's verdicts
    baselines/               verdicts of the sequential agent, the one-shot agent and typed falsification
paper/                   one script per figure and table, Source Data, Supplementary Tables
experiments/             every experiment behind the paper, grouped by Results section
    1_sequential_agent/          test beds in four fields and the sequential agent on them          (Figs 1, 2)
    2_other_agents_and_models/   one-shot agent, agent frameworks, 14 models, claims written by people (Fig. 3b,c)
    3_record_checks/             checks on records without data, the fifth claim type                (Fig. 3d,e)
    4_published_claims/          typing and auditing published claims                                (Figs 4, 5)
docs/                    analysis plans and notes on this release
shared/                  path and plot-style helpers used by the scripts
```

[`experiments/README.md`](experiments/README.md) lists every experiment folder with the display items that use it, and
[`paper/README.md`](paper/README.md) maps each figure and table to its script and inputs.

## Data and models

The benchmark covers four fields. Three use public data (NLSY79 as packaged in DiscoveryBench, 1000 Genomes Phase 3 and
NHANES), which are not redistributed here; the download and build scripts are included. The imaging test beds and the
audit of published claims use participant-level data of ten cohorts and one institutional dataset, which are held under
the data use agreement of each study and cannot be redistributed. The harmonization code rebuilds the analysis tables
from each cohort's own release, and a synthetic replica of the imaging table, built from aggregate statistics only, is
included (`experiments/1_sequential_agent/frontier_models/data/synth_D/`), with synthetic versions of 628 imaging tasks.

Not included: transcripts of the agents and raw model outputs, which can contain values printed from cohort data; the
texts of published papers (PubMed and PubMed Central identifiers are given); individual annotators' forms; the claims
written by people for the wording test; the code of the two agent frameworks, which were run from their public
repositories; and the code that connected to hosted models. [`docs/README.md`](docs/README.md) gives the details, the
keys used for models in file names and the placeholders for local resources.

The sequential agent is POPPER (github.com/snap-stanford/POPPER) at commit 59611864, with the patch for locally served
models in `experiments/1_sequential_agent/imaging_test_beds/popper_patch/`.

## License

MIT (see [`LICENSE`](LICENSE)).
