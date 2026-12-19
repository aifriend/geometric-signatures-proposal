<h1 align="center">Geometric Signatures of Computational Motifs</h1>

<p align="center">
  <em>Code from a closed, exploratory project on patterns of neural computation.</em>
</p>

<p align="center">
  <img alt="Python"    src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white">
  <img alt="PyTorch"   src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white">
  <img alt="uv"        src="https://img.shields.io/badge/uv-DE5FE9?style=flat">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white">
  <a href="https://github.com/aifriend/geometric-signatures-proposal/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/aifriend/geometric-signatures-proposal/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="License"   src="https://img.shields.io/badge/license-MIT-green.svg">
  <img alt="Status"    src="https://img.shields.io/badge/status-closed-lightgrey.svg">
</p>

> [!IMPORTANT]
> **This project is closed, and its central claim was not established.**
>
> Earlier versions of this page said that four patterns of neural activity "separate cleanly" and that this stage of the work was done. I withdrew those statements in December 2026, after reviewing the project on 24 November 2026. Please do not cite them, the old results table or the figures.

---

## The question

Neuroscientists describe a few computations that brain circuits seem to reuse, often called **computational motifs**. This project looked at four of them: normalization and gain modulation, attractor dynamics, selective gating, and expansion recoding.

The question was whether each motif leaves its own **geometric signature**, meaning a recognisable shape in the activity of a whole population of neurons. I trained small recurrent neural networks with one motif removed at a time and compared their activity with that of the complete network.

The question is still open. This project did not answer it.

## What the review found

- **Invalid recordings.** In 8 of the 50 training runs, the recorded activity contained no valid numbers. Five of those runs had normalization removed, and three had expansion recoding removed.
- **Invalid comparisons that looked significant.** In [`comparisons.json`](figures/phase2/comparisons.json), 14 of the 124 comparisons have no valid effect but still carry a p-value of about 0.001, which normally counts as statistically significant. Four of the six figures counted them.
- **No correction for many tests.** The project planned to correct for making many comparisons at once. Neither the results file nor the figures applied that correction.
- **The main test was never run.** The plan was to check whether the motif of an unseen network could be identified from its activity.
- **Failed training was mixed with real effects.** Some networks did not learn their tasks. A low score could therefore come from poor training and not from the missing motif.
- **Wrong numbers on this page.** It said that 200 models were trained, but the saved records show 50: ten for each of five network versions. The results table also marked the motifs as separable with MARBLE, a method that studies how activity changes over time. The text below it gave a silhouette score, which measures how well groups separate. Neither result appears in the published results file.
- **No confirmed result on brain data.** The code can load two public sets of brain recordings, but no confirmatory test on them was completed.

## What was withdrawn

- The results table and the statement that all four motifs separate.
- The main picture. Its four panel names did not match the project's four motifs.
- The words "PhD codebase" and the thesis citation. I wrote this project as a proposal for doctoral research, and it did not become a thesis.

The figures and the results file stay in [`figures/phase2/`](figures/phase2/), so that anyone can check what went wrong.

## What the code measures

The repository contains a recurrent network with four removable parts, generators for four synthetic tasks, the analysis methods below and an automated test suite.

| Method | What it captures |
|---|---|
| **Representational similarity analysis (RSA)** | How different the population's states are between conditions |
| **Centered kernel alignment (CKA)** | How similar the activity is between two halves of the trials, and between periods of time |
| **Persistent homology** | Loops and holes in the shape of the activity |
| **Population geometry** | The number of dimensions, the separation between conditions, and the speed and length of the activity's path |
| **MARBLE** (experimental) | Local patterns in how the activity changes over time |

## Project structure

```
.
├── src/geometric_signatures/
│   ├── cli.py              # `geometric-signatures` entry point (train, analyze, compare, status)
│   ├── motifs.py           # The four motif switches and single-ablation variants
│   ├── tasks.py            # Task battery definitions
│   ├── config.py           # Experiment YAML loading
│   ├── population.py       # Population activity container
│   ├── models/             # Constrained RNN architectures
│   ├── training/           # Trainer and checkpoints
│   ├── analysis/           # Similarity (CKA/RSA), geometry, topology and MARBLE methods
│   ├── statistics/         # Bootstrap, permutation tests, aggregation, multiple-comparison correction
│   ├── comparison/         # Cross-system (RNN vs. biological) comparison
│   ├── data/               # IBL and Allen loaders, neural preprocessing
│   ├── pipeline/           # Train / analyze / statistics stages and runner
│   ├── figures/            # Plotting and paper style
│   ├── tracking.py         # Experiment catalog
│   └── reproducibility.py  # Seeding
├── config/                 # Experiment YAML configs (baseline and ablation template)
├── scripts/                # Figure script and Streamlit dashboard
├── figures/phase2/         # Withdrawn figures and comparison data, kept for checking
├── tests/
├── pyproject.toml          # uv / PEP 621
└── README.md
```

## Getting started

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (or any modern Python env manager)
- A GPU is strongly recommended for training (any 12GB+ NVIDIA card works); analysis runs on CPU

### Installation

```bash
git clone https://github.com/aifriend/geometric-signatures-proposal.git
cd geometric-signatures-proposal
uv sync --extra dev --extra train --extra analysis --extra figures --extra dashboard
```

Training needs the `train` extra (PyTorch), the analysis methods need `analysis`, figures need `figures`, and the dashboard needs `dashboard`.
MARBLE is installed separately; see the note in `pyproject.toml`.

### Run the training and analysis again

These commands use the configuration of the saved training runs: five network versions with ten seeds each, and four analysis methods. The analysis still has the problems described above.

```bash
# Train the complete model and every single-motif ablation (ten seeds each)
uv run geometric-signatures train config/experiment.ablation_template.yaml --output-dir runs/phase2

# Analyze the trained models
uv run geometric-signatures analyze config/experiment.ablation_template.yaml --output-dir runs/phase2 --with-stats

# Launch the dashboard
uv run streamlit run scripts/streamlit_dashboard.py
```

The `status` command does not work, because training never writes the list of runs that it reads.

### Scripts

Helper scripts for long training runs live in `scripts/`. The Google Cloud ones read their settings from environment variables and have no defaults, so set them before running.

| Script | What it does | Required environment variables |
|---|---|---|
| `scripts/backup-runs.sh` | Uploads finished seeds from `runs/phase2` to a Cloud Storage bucket, shows backup status, or restores them. | `GCP_PROJECT`, `GCS_BUCKET`, plus `GCS_LOCATION` only if the bucket must be created |
| `scripts/clean_training.sh` | Stops leftover training processes and moves incomplete seed folders to the trash. | None |
| `scripts/gcp-deploy.sh` | Creates, monitors and destroys a Compute Engine virtual machine that trains the ablation. | `GCP_PROJECT`, `GCP_ZONE`, `GCP_VM_NAME` (and `GCS_BUCKET` for `download`) |
| `scripts/safe-delete.sh` | Moves files to the macOS Trash instead of deleting them, with a restore option. | None |
| `.python-version` | Pins Python 3.12 for `uv`. | None |

### Compare two systems

The `compare` command was meant to compare a trained network with a brain recording. It does not work, because it looks for file names that the analysis step does not create. Its method also had a flaw. It treats "no difference was detected" as "the signatures are the same", and the first does not prove the second.

Loaders for the two public sets of brain recordings are in `src/geometric_signatures/data/` (`ibl.py` and `allen.py`).

## Citation

To credit the code, use the software citation in [`CITATION.cff`](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE).

## Author

**Jose Lopez** — AI engineer in Madrid, working on the intersection of biological and artificial intelligence.

- GitHub: [@aifriend](https://github.com/aifriend)
- LinkedIn: [jafdl](https://www.linkedin.com/in/jafdl)
- Website: [auto-latam.com](https://auto-latam.com/en)

## Acknowledgments

- The MARBLE library authors for the geometric-invariant tooling
- The International Brain Laboratory and Allen Institute for releasing their recordings to the public
- The wider population-dynamics community (Vyas, Golub, Sussillo, Maheswaranathan, and others) whose work motivated the choice of motifs
