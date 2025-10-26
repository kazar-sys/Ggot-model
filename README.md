# GGOT — Gaussian Graphical Optimal Transport

This repository implements the **GGOT (Gaussian Graphical Optimal Transport)** model described in the accompanying paper. It analyzes gene network evolution across disease stages, detects the **tipping point**, and identifies **trigger molecules** responsible for transitions.

---

## 📁 Project Structure

```
project/
├── run_model.py                 # Main pipeline
├── data_visualization.py        # Visualization utilities
├── ggot_model.py                # Core GGOT model class
├── gaussian_graphical_model.py  # Covariance computation + PPI integration
├── optimal_transport.py         # Wasserstein distance and transport map
├── local_wasserstein.py         # Local decomposition (LWD)
├── ppi_loader.py                # PPI network loading
├── environment.yaml             # Conda environment
└── data/
    ├── dataset.mat              # Expression data
    └── ppi_matrix.csv           # PPI network matrix
```

---

## ⚙️ Environment Setup

```bash
conda env create -f environment.yaml
conda activate ggot-env
```

Required files:
- `data/dataset.mat` → MATLAB file with expression data (`X`, `labels`)
- `data/ppi_matrix.csv` → PPI matrix with values in [0, 1]

---

## 🚀 Run the Model

Basic command:
```bash
python run_model.py -d dataset.mat -p ppi_matrix.csv --plot --save
```

### Main arguments
| Argument | Description | Default |
|-----------|--------------|----------|
| `-d`, `--dataset` | Name of the `.mat` file in `data/` | `dataset.mat` |
| `-p`, `--ppi` | Name of the PPI file in `data/` | `ppi_matrix.csv` |
| `--no_ppi` | Disable PPI integration | False |
| `--trigger_molecules` | Number of top trigger molecules | 200 |
| `--plot` | Display GWD/LWD plots | False |
| `--save` | Save results in `result/` | False |

---

## 📊 Output

- **Console:** tipping point stage and list of top trigger molecule indices.
- **Plots:**
  - Global Wasserstein Distance (GWD) curve by stage
  - Local Wasserstein Distance (LWD) heatmap for top genes
- **Results file:** `result/<dataset>_result.npy` containing:
  ```python
  {
      'tipping_point': int,
      'gwd_scores': {stage: distance},
      'top_triggers_indices': [gene indices]
  }
  ```

---

## 🧪 Example

```bash
python run_model.py -d dataset.mat -p ppi_matrix.csv --plot --save
```

Typical output:
```
=== GGOT analysis on dataset: dataset.mat ===
Using PPI: True

Tipping point detected: Stage 3
Top 200 trigger molecules: [103, 77, 245, 51, 330, ...]
Results saved in: result/dataset_result.npy
Total time: 2 minutes
```

---

## 👤 Author

Configured by **Simon Zarka**, based on the original GGOT model described in the paper.

