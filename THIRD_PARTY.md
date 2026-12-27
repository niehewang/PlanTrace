# Sources and attribution

## Data

The benchmark files are obtained directly from the original providers. No
dataset, trained weight file or third-party package is bundled. Check the
provider terms for your use before downloading.

- Transportation Networks for Research Core Team.
  [Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks/tree/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d).
  The [terms and citation guidance](https://github.com/bstabler/TransportationNetworks/blob/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d/README.md#license)
  limit the datasets to academic research and require source attribution.
  Report the access date and include the individual network sources. The four
  network and assignment pairs are Barcelona, Winnipeg, Chicago-Sketch and
  chicago-regional. Consult their respective upstream directories.
- [Electricity price forecasting benchmark, fixed data record](https://doi.org/10.5281/zenodo.4624805).
  Check the record for terms, attribution and the recommended citation. Use
  the NP, DE, FR and BE tables. Forecasting uses historical prices, calendar
  features and a fixed training period. The scheduling problem is simulated.

## Methods

The code adapts published decision rules to binary responses and fixed query
budgets. The experiments do not reproduce the original datasets or evaluation
interfaces of these methods. Use the original publications when citing them.

- [EC-squared and class identification](https://proceedings.neurips.cc/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf)
- [Generalized binary search](https://doi.org/10.1109/TIT.2011.2169298)
- [Target information gain and noisy active learning](https://proceedings.mlr.press/v54/chen17b.html)
- [IPGuard](https://doi.org/10.1145/3433210.3437526)
- [ModelDiff](https://doi.org/10.1145/3460319.3464816)
- [Sample correlation](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ed189de2611f200bd4c2ab30c576e99e-Abstract-Conference.html)
- Model provenance testing by Nikolic et al. The adaptation in
  src/provenance.py rescales evidence from the paid transcripts.

The active policies use deterministic library predictions for acquisition and
a symmetric bit error model for updating. A binary decision-distance vector
can vanish, in which case its ModelDiff score is set to zero. The binary
sample-correlation score uses the same questions as IPGuard and is invariant to
global label reversal. These adaptations limit cross-task interpretations.

The third-party dependencies are installed separately from requirements.txt.
Consult the upstream packages for their respective licenses and notices.
