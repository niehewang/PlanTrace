# PlanTrace

PlanTrace tests whether a planning service reuses a learned cost model.
Change the cost of one road segment or one hour of operation, then ask
whether the revised plan still uses it. This repository implements these
one-bit queries for routing and day-ahead scheduling, evaluates false alarms
against independent models and checks when queries distinguish two known
candidates.

## Install and test offline

Use a fresh clone or extraction with a writable root. The reference interpreter is
CPython 3.12.1. Create a virtual environment outside the package, activate
it and install the numerical dependencies.

    python -m pip install -r requirements.txt
    python -B reproduce.py audit
    python -B reproduce.py smoke

After dependency installation these checks need no network, data or accounts.
The smoke suite covers toy graph and scheduling oracles, query counts, adaptive
policy replay, tied scores, clustered resampling, neural training and compression,
exact certificates, and a deliberately damaged synthetic file inventory.
Use normal Python mode so numerical assertions remain active. The CPU drivers set
library thread counts to one. No GPU is needed.

## Data

Read THIRD_PARTY.md before deciding whether to download the inputs.
Only the fetch step makes network requests. The catalog in config/inputs.json
lists twelve original files with fixed locations, byte counts and SHA-256 hashes.

    python -B reproduce.py fetch
    python -B reproduce.py inputs

Alternatively, place the exact upstream files under data/ following their
relative catalog paths and run inputs. That command verifies the files and
generates local lookup tables. Nothing is downloaded by inputs. To use only
the electricity extension, add --energy-only to fetch or inputs. A bad file
is reported instead of overwritten. Replace that file with the exact version
before continuing. Keep data outside any redistribution.

## Rebuild

Run each command once in the same fresh extraction. The first command trains
the full tree collection from random seeds. Expect substantially more work
than the synthetic checks. Use a filesystem with room for all model arrays,
transcripts and estimates, plus at least 3 GiB of free space throughout.

    python -B reproduce.py trees
    python -B reproduce.py comparison
    python -B reproduce.py pairs
    python -B reproduce.py bridge
    python -B reproduce.py composite
    python -B reproduce.py screen
    python -B reproduce.py nearby
    python -B reproduce.py neural
    python -B reproduce.py transfer
    python -B reproduce.py passive
    python -B reproduce.py margin

The dependencies and outputs are as follows.

| Step | Required local output | Main files under artifacts/STEP |
|---|---|---|
| trees | none | Per-task prediction blocks, model lineages, instances, utilities and bank.json |
| comparison | trees | per_source.csv, coverage.csv, summary.csv, timing.csv, utility.csv, transcripts and conditional inference |
| pairs | trees | cases.csv, matched.csv, quantization.csv, summary.csv and certificate witnesses |
| bridge | trees, comparison | Corrected boundary scoring, wider margins, decision matches, greedy selection, coverage.csv and summary.csv |
| composite | trees, complete comparison | Two calibration families, utility.csv, per_source.csv, summary.csv and macro.csv |
| screen | trees, comparison, composite | Twelve-source ranks, by_task.csv, macro.csv, changes.csv and screen.npz per task |
| nearby | trees | Rounding comparisons, cases.csv, matched.csv, quantization.csv, matched_levels.csv and summary.csv |
| neural | none | Per-market trained parameter arrays, forecasts, utilities, seeds and bank.json |
| transfer | neural | Matched control comparisons, utility.csv, coverage.csv, per_source.csv and summary.csv |
| passive | trees, neural | Zero-fee observations, per_source.csv, coverage.csv, summary.csv and macro.csv |
| margin | trees, neural | Direction, magnitude and standardized pricing, per_source.csv, coverage.csv and summary.csv |

Each stage writes a local inventory on completion. To verify existing outputs
without training or scoring, repeat a stage command with --verify-only. For example

    python -B reproduce.py comparison --verify-only

Verification checks upstream inputs, ordered tasks, intermediate hashes and local
products. It cannot establish agreement with a different machine's numerical
results. An interrupted directory is never resumed or overwritten. Use a fresh
extraction for an independent rerun. Keep output folders local. The bundled
source checksum list detects accidental changes, not malicious replacement of
the entire archive. Numerical libraries and CPU implementations can affect
rounding, particularly near tied optimal plans.

## Checking ties in quantized costs

For synthetic checks alone, use the first command below. Once trees and
nearby have completed, verify their local outputs and run the last command.
It prints a JSON report to standard output without changing either stage.
For a file copy, redirect the report outside the package directory.
Both log-ratio formulas, log(y/x) and log(y) - log(x), must agree on the
single-query test. Logs and the original source gaps use binary64.

    python -B scripts/quantization_check.py --self-test
    python -B reproduce.py trees --verify-only
    python -B reproduce.py nearby --verify-only
    python -B scripts/quantization_check.py

The check keeps the unquantized source gaps fixed. Integer arithmetic on
quantization codes and a common denominator for the stored offset and step
recover exact cost differences before conversion to the original units.
For schedules, the six-hour offset cancels. For routes, path lengths may
differ and the offset must be included. The 1e-9 diagnostic checks separation
from nonzero values after the arithmetic comparison. It does not classify ties.

Read summary.both.counts for totals, or inspect road and power separately.
The all_ and stable_ prefixes distinguish the two positive-gap supports.
The fields ending in k1 and k3 count pairs whose archived 19-level
certificates used at least one exact tie. This does not imply that no
alternative certificate exists. Fields ending in previously_single and
reconstructed_single compare the strict one-query criterion C > 1 for
items with two positive gaps. No multistep menu is rebuilt. In detail,
j and object_index are zero-based source and item indices. Each item
index refers to an instance row before the selection of the price menu.

## Reading the boundary diagnostics

The comparison step preserves the original clean 16-query ablation as recorded.
A code review identified a mismatch between its quoted prices and its scoring
rule. The bridge step reports the correction and the wider-margin controls
separately. These supplementary analyses leave the five primary contrasts and
their uncertainty intervals unchanged.

| Step and method field | Queries and interpretation |
|---|---|
| comparison / anchor | Historical scoring mismatch. After six bisections the ten offsets alternate +0.006 and -0.006, but the recorded vote expects a positive bit when the design median log deviation is negative. These signs can be reversed. This row cannot establish poor performance of boundary queries. |
| bridge / BoundaryCorrected | Clean 16-query replay of the same saved transcript. The code recovers the scale midpoint from its six prefix bits, checks suffix task IDs and quoted prices, and expects a positive bit for each negative offset. It keeps the evidence tie-break and recalibrates against the 99 corrected control scores. No new service calls are made for this correction. |
| bridge / IPWide | A new fully charged panel on the same random non-anchor task order as IPGuard. It replaces the nominal margin 0.006 by 0.006 plus half the final bisection bin and scores suffix agreement. |
| bridge / SACWide | Binary sample-correlation similarity on the IPWide responses, with the same smoothing as SAC. These two scores share the new panel and cannot count as independent replications. |

With m = min(6, floor(B/2)), the half-bin width is 0.5 / 2^m. It can exceed
0.006 even for an exact source. The wider margin accounts for that residual
scale uncertainty. A synthetic check uses 201 scales spanning the closed
interval [-0.5, 0.5] at each budget. Its exact-source agreement check assumes
fixed scale and error-free replies. Quantization, flips and drift can change
agreement. The wide panel costs B calls, including all m prefix queries.
The greedy selector uses another B calls. The wide variants cover clean
budgets 8, 16 and 32 plus grid, noise and drift at budget 16.

Read method, condition and B together in each stage's per_source.csv and
summary.csv. For a task and source, inspect TASK/owner_XX.npz under the
corresponding step directory. Original fields are clean16_anchor_case,
clean16_anchor_toll, clean16_anchor_bit, clean16_anchor_score and
clean16_anchor_p. The corrected fields in bridge are clean16_BoundaryCorrected_score
and clean16_BoundaryCorrected_p. For each wide condition prefix (clean8,
clean16, clean32, grid16, noise16 or drift16), append _wide_case, _wide_toll,
_wide_paid or _wide_bit for task IDs, quoted prices, charged prices and
responses. Append _IPWide_score, _IPWide_p, _SACWide_score or _SACWide_p
for the two readouts and their separate calibration values. For example,
grid16_wide_paid records the rounded fees. Interpret paired stress settings as
related evaluations because they can share random draws.

## Two calibration families

The original distribution-shift diagnostic motivated a separate follow-up.
The composite stage keeps the original clean 16-query scores and thresholds.
It requires complete primary results for all eight tasks and twelve sources
per task. Each task gets 79 new random forests trained on the original split.
The first 39 form a second calibration sample. The remaining 40 are new test
negatives. These models have no role in selecting queries. The 32 earlier
alternative forests supply neither calibration scores nor test scores here.

For each calibration sample, the upper-tail rank is one plus the number of
calibration scores greater than or equal to the test score, divided by one plus
the size of that sample. The new rule requires both ranks to be at most 0.05.
Compare original and composite counts on the same 100 independent controls,
40 new random forests and 10 half-reuse targets per source. In per_source.csv,
lost counts decisions that change from positive to negative. In summary.csv
and macro.csv, reduction is the original positive rate minus the new rate.
It represents fewer false alarms on negatives and lost detections on positives.
The nesting of positive decisions does not establish an improvement in AUROC.
Marginal control for a covered family requires score exchangeability with its
own calibration group. It does not extend to arbitrary new model families.
Use the published grouping logic when averaging. Negative identities are
shared across sources within a task.

## Twelve-source screening

The screen step compares each model with all twelve sources of its task.
It keeps model identities aligned across columns, using a separate reset
conversation for each source. Each method spends 12 times 16 queries per
target, including six anchor queries in each conversation. The multiplier
is fixed within a conversation and may differ between conversations. Scores
already available for the same model and source are reused. Each of the
120 half-reuse targets per task receives eleven additional conversations.

Before issuing new queries, the driver checks the method order, model seeds
and row identities in all 96 composite archives. Each rf_kind array must
contain 39 rf_cal rows followed by 40 rf_test rows. The output tables use
the shorter name rf for the 40 evaluated models only. The offline smoke
test exercises the archive reader, row alignment, additional queries and
whole-row ranks with synthetic data. It also rejects mislabeled, reordered
or misaligned inputs before requesting any new answers.

The local_et rule uses separate source-column ranks. The global_et rule
calibrates with the maximum of each intact null row. The corresponding
local_max and global_max rules additionally require agreement across the
two calibration families. Results include any positive, top-score ties,
correct attribution and incorrect attribution. A global alarm need not
identify the correct origin. Read changes.csv together with macro.csv
to see the cost of a more restrictive decision.

## Nearby known candidates

The nearby stage uses a source model and its rounded prediction vector.
It studies separation of a known pair under uncertain service scales.
The paired models come from the same trained root, so discrimination between
them cannot be interpreted as a test of independent training. Keep the
support groups separate and retain cases where a requested comparison is
unavailable. The cases directory records individual witnesses and decisions.

For each of the 96 sources, the all support uses all finite jointly positive
fees. The stable support first retains fees at or above the median of the
source's finite positive fees, then intersects that set with the rounded
candidate's positive support. Both views concern the same source pair. A
support smaller than 32 is recorded as insufficient. The 192 source-support
rows in cases.csv therefore represent 96 distinct pairs. Inspect
matched_levels.csv for all three menu resolutions and matched.csv for the
19-level subset. Output rounding in this experiment acts on predictions.
The separate neural extension quantizes weight matrices.

## Zero-fee and pricing diagnostics

The passive row in the original comparison restricts the problem to choices
already supported by the source and all 24 design references. The separate
passive step allows all candidate tasks and fixes every fee to zero. It ranks
items by how often references disagree with the source bit, breaks ties by
input order, and takes at most one item per directed origin-destination pair
or day. Strictly positive critical fees yield a positive bit. There is no
anchor phase. PassiveAll reports agreement at budgets 8, 16 and 32.
PassiveRare weights the same bits by -log((25-d)/26), where d counts
disagreeing references. Read the coverage table to distinguish changes in
the question pool from the effect of a nonzero price.

The exploratory margin step uses seven clean 16-query schedules. After the
six anchor queries it compares opposite quote directions at each of three
magnitudes. The balanced schedule uses reference deviations relative to the
anchor and equalized standardized margins. The weighted readout uses the
same answers with log-odds weights. The Gaussian approximation is a design
assumption. This sensitivity analysis leaves the original score unchanged.
Both diagnostics report tree and neural model families separately and
reuse the same underlying candidates. They supply no new independent datasets.

## Analysis map

- src/model_bank.py generates 24 design references, 99 calibration controls,
  100 independent controls, 32 alternative-forest controls and 12 source
  models per task. Replacement of fractions of the constituent trees is
  controlled experimentally. The central positive group shares half the trees.
- src/one_bit.py and src/benchmark_panels.py implement the service, acquisition
  and baselines. Each budget includes its paid calibration queries. The clean
  16-query condition is the central comparison. Other budgets, quantized costs,
  response flips and drift are reported separately. A pricing intervention is
  specific to one task and one item. The simulated service resets after a query.
- src/bootstrap_auc.py averages AUROC within each source, then across sources
  and equally weighted datasets. Ties receive half credit. The 9,999 paired
  resamples preserve common negative identities across sources. Five contrasts
  use a Bonferroni correction. SAC is supplementary. Only a fully populated
  design yields inference.json and resamples.npz. Inspect coverage.csv even
  when these files are absent.
- src/certificates.py and src/pair_benchmark.py separate two known candidates
  with independent unknown scales. The pair evaluation preserves incomplete
  support and impossible cases. Its idealized menu and tie handling differ
  from the unknown-target discrimination task.
- src/anchor_distance.py checks arbitrary-tie Hamming separation conditional on
  the common anchor prefix and a fixed query suffix.
- src/robust_panel.py and src/provenance.py implement additional selection and
  scoring rules. A score computed after adaptive selection need not have the
  same calibration as its counterpart for fixed tests.
- src/neural_bank.py generates 30-epoch networks and checkpoints after 2 and
  10 more epochs. The four independent continuation orders per source have
  paired controls trained from scratch with the same tail order. Other controls
  receive the same pruning or weight quantization. Checkpoints from the same
  training path are dependent. The transfer analysis compares like transformations.

## Scope, citation and rights

These experiments use local simulated services. They measure evidence under
specified reuse transformations. Similar behavior can have other explanations.
Scores do not determine ownership, infringement or intent. This package covers
the held-out comparisons and extensions, excluding exploratory development.
It includes source code and reproduction instructions only.

For reporting, identify PlanTrace by the Git commit or the checksum of the
distributed archive. Cite the original data sources and the methods used, as
listed in THIRD_PARTY.md. No separate software license is granted here. Third-party
terms remain with their respective rightsholders. See SECURITY.md for safe use.
