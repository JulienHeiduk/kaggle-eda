# Kaggle EDA

Exploratory data analysis notebooks for Kaggle datasets and competitions. Each notebook lives in its own folder with the `kernel-metadata.json` needed to publish it on Kaggle, where it is public under [zoupet](https://www.kaggle.com/zoupet/code).

## Notebooks

| # | Dataset | Notebook | Source | On Kaggle |
|---|---------|----------|--------|-----------|
| 1 | Toyota Stock Market Intelligence (1980–2026) | [`toyota-stock-eda.ipynb`](notebooks/toyota-stock-market-intelligence/toyota-stock-eda.ipynb) | [dataset](https://www.kaggle.com/datasets/mdmahfuzsumon/toyota-stock-market-intelligence-19802026/data) | [notebook](https://www.kaggle.com/code/zoupet/toyota-stock-market-intelligence-eda) |
| 2 | Energy Economics Curated Dataset | [`energy-economics-eda.ipynb`](notebooks/energy-economics-curated/energy-economics-eda.ipynb) | [dataset](https://www.kaggle.com/datasets/sandhyapalaniappan/energy-economics-curated-dataset) | [notebook](https://www.kaggle.com/code/zoupet/energy-economics-curated-dataset-eda) |
| 3 | AXP Time Series Stock Data (1972–2026) | [`eda.ipynb`](notebooks/axp-time-series-stock-data-19722026/eda.ipynb) | [dataset](https://www.kaggle.com/datasets/borovai0/axp-time-series-stock-data-19722026) | [notebook](https://www.kaggle.com/code/zoupet/axp-time-series-stock-data-1972-2026-eda) |
| 4 | Pokemon Complete Stats (Gen 1–9) | [`eda.ipynb`](notebooks/pokemon-complete-stats-gen-1-to-gen-9/eda.ipynb) | [dataset](https://www.kaggle.com/datasets/ibrahimqasimi/pokemon-complete-stats-gen-1-to-gen-9) | [notebook](https://www.kaggle.com/code/zoupet/pokemon-complete-stats-gen-1-to-gen-9-eda) |
| 5 | Global War & Conflict Impact (1950–2024) | [`eda.ipynb`](notebooks/global-war-and-conflict-impact-dataset-19502024/eda.ipynb) | [dataset](https://www.kaggle.com/datasets/khushikyad001/global-war-and-conflict-impact-dataset-19502024) | [notebook](https://www.kaggle.com/code/zoupet/global-war-conflict-impact-1950-2024-eda) |
| 6 | Santa 2026: Step-Savings & Waste Forensics | [`eda.ipynb`](notebooks/santa-2026-step-savings-and-waste-forensics/eda.ipynb) | [dataset](https://www.kaggle.com/datasets/muhammadahmeddata/santa-2026-step-savings-and-waste-forensics) | [notebook](https://www.kaggle.com/code/zoupet/santa-2026-step-savings-and-waste-forensics-eda) |
| 7 | Santa 2026 Own Solver Programs | [`eda.ipynb`](notebooks/santa-2026-own-solver-programs/eda.ipynb) | [dataset](https://www.kaggle.com/datasets/sidhaarthshree/santa-2026-own-solver-programs) | [notebook](https://www.kaggle.com/code/zoupet/santa-2026-own-solver-programs-eda) |
| 8 | Santa 2026 Public Frontier Bank 127,364 | [`eda.ipynb`](notebooks/santa-2026-public-frontier-bank/eda.ipynb) | [dataset](https://www.kaggle.com/datasets/coltondowning/santa-2026-public-frontier-bank) | [notebook](https://www.kaggle.com/code/zoupet/santa-2026-public-frontier-bank-eda) |
| 9 | Santa 2026 - The Elf Calculator | [`eda.ipynb`](notebooks/santa-2026/eda.ipynb) | [competition](https://www.kaggle.com/competitions/santa-2026/data) | [notebook](https://www.kaggle.com/code/zoupet/santa-2026-the-elf-calculator-eda) |

### Santa 2026 series

Notebooks 6–9 belong together and build on one another:

- **6. Step-Savings & Waste Forensics:** how the competition's baseline programs waste steps.
- **7. Own Solver Programs:** a hand-written solver's programs, compared puzzle by puzzle with the baseline (uses dataset 6).
- **8. Public Frontier Bank:** a merge of the best public programs, compared with the solver and the baseline (uses datasets 6 and 7).
- **9. The Elf Calculator:** the competition puzzles themselves: per-puzzle features, number structure of the targets, practice-family fingerprints and a family estimate for every scored puzzle.

## Project structure

```
├── data/                    # CSVs used by the notebooks (competition files are not tracked)
├── notebooks/               # one folder per dataset: eda.ipynb + kernel-metadata.json
│   ├── toyota-stock-market-intelligence/
│   ├── energy-economics-curated/
│   ├── axp-time-series-stock-data-19722026/
│   ├── pokemon-complete-stats-gen-1-to-gen-9/
│   ├── global-war-and-conflict-impact-dataset-19502024/
│   ├── santa-2026-step-savings-and-waste-forensics/
│   ├── santa-2026-own-solver-programs/
│   ├── santa-2026-public-frontier-bank/
│   └── santa-2026/
└── .gitignore
```

Notebooks are committed without outputs; the outputs are on the Kaggle versions.

## Setup

Requires Python with `pandas`, `numpy`, `matplotlib`, `jupyter` and `kaggle`.

1. Create an API token on your [Kaggle account page](https://www.kaggle.com/settings) and save it, without a trailing newline, to `~/.kaggle/access_token`.
2. Download a dataset into `data/`:

   ```bash
   kaggle datasets download -d <owner>/<dataset> -p data/ --unzip
   ```

3. **Competition data** (notebook 9) can't be redistributed, so it's not in the repo. Accept the [competition rules](https://www.kaggle.com/competitions/santa-2026/rules) first, then:

   ```bash
   kaggle competitions download -c santa-2026 -p data/
   ```

   and unzip it into `data/`. The three files are listed in `.gitignore`.

## Running the notebooks

- **Notebooks 6–9** find their data with a `find_file` helper that searches `/kaggle/input` and then `../../data`, so the same file runs on Kaggle and locally. Run them from their own folder:

  ```bash
  cd notebooks/santa-2026 && jupyter nbconvert --to notebook --execute --output /tmp/executed.ipynb eda.ipynb
  ```

- **Notebooks 1–5** read from hard-coded `/kaggle/input/...` paths, so they only run on Kaggle as they are.

## Publishing to Kaggle

```bash
kaggle kernels push -p notebooks/<folder>
kaggle kernels status zoupet/<kernel-id>
```

Kaggle builds the notebook's address from its title. For notebooks 2, 3 and 5, the `id` in `kernel-metadata.json` doesn't match the published address listed above.

## Workflow

New notebooks are produced with the `/data:eda` Claude Code command, which takes a Kaggle dataset or competition link. It downloads the data and computes the EDA, then writes and runs the notebook locally. It checks every number in the text against the output, updates this README, opens a pull request, and publishes and checks the notebook on Kaggle. The command lives in `.claude/commands/data/eda.md`, which is not tracked (`.claude/` is in `.gitignore`).
