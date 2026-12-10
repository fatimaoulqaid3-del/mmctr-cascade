# MM-CTR Cascade — Multimodal Click-Through Rate Prediction

A two-stage multimodal recommendation pipeline built for the **MM-CTR challenge** using **MicroLens_1M_x2**.

The project first learns a 128-dimensional representation for each video from its text, image, tags and item ID. It then uses these frozen item representations together with user interaction history to estimate the probability that a user clicks a target video.

![MM-CTR Cascade architecture](docs/architecture.jpeg)

## Results

The following metrics are taken from the notebook's recorded **validation** run. They are not test-set or Codabench leaderboard scores.

| Model | Best epoch | Validation AUC | Validation LogLoss |
|---|---:|---:|---:|
| Seed 2025 | 5 | 0.7970 | 0.4048 |
| Seed 2026 | 4 | 0.7975 | 0.4032 |
| Seed 2027 | 4 | 0.7971 | 0.4032 |
| **Ensemble (mean of 3 seeds)** | — | **0.8052** | **0.3967** |

The ensemble averages the three models' predicted click probabilities. The best checkpoint for each seed is selected using validation AUC.

> **Evaluation note:** selecting the best epoch on the validation set makes the reported validation metrics model-selection metrics. The unlabeled test set is used only to generate predictions; no test AUC or test LogLoss is reported here.

## Dataset

The notebook uses **MicroLens_1M_x2**. The dataset is not included in this GitHub repository.

Expected files:

- `train.parquet`
- `valid.parquet`
- `test_unlabeled.parquet`
- `item_info.parquet`
- `item_raw_feature.parquet`

Dataset source: [ModelScope — reczoo/MicroLens_1M_x2](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2).

The notebook searches Kaggle's attached input folders first. If it cannot find `train.parquet`, it attempts to download the dataset with `modelscope`.

## Method

### Stage 1 — Multimodal item embedding (Task 1)

**Goal:** learn one 128D vector for each item.

Inputs:
- BERT text features: 768D
- CLIP-RN50 image features: 1024D
- 5 item tag IDs
- Item ID

The item tower projects BERT and CLIP to 256D each, represents tags with a 64D embedding, and optionally adds a 64D learned item-ID embedding. The four branches are concatenated (640D), passed through an MLP (640 → 256 → 128), and L2-normalized.

A SASRec-style causal Transformer user tower (2 layers, 2 heads) is used during Stage 1 training. The objective combines sampled next-item prediction with a BERT–CLIP alignment loss. ID dropout is applied to the learned item-ID branch.

**Output:** `emb_base.npy`, containing 91,718 item vectors of dimension 128 (including the padding row).

### Stage 2 — CTR prediction (Task 2)

**Goal:** estimate the click probability for a target item given a user's interaction history.

The Stage 1 item embeddings are frozen and z-score normalized. MiniBatchKMeans assigns item clusters (256 clusters; padding is kept separately). The shared item representation combines:

- item ID embedding: 32D
- tag embedding: 16D
- likes-level embedding: 4D
- views-level embedding: 4D
- projected frozen Stage 1 embedding: 64D
- cluster embedding: 16D

These features (136D) are projected to a 128D representation.

The model encodes the last 30 history items with positional embeddings and a Transformer encoder (2 layers, 4 heads, padding mask). Target attention combines the target item with the encoded history. Additional features include the history mean, target–history interaction, eight cosine-similarity statistics, and normalized history length.

The prediction head uses LayerNorm, a 3-layer DCN-v2 cross network, and an MLP (521 → 256 → 128 → 1), followed by a sigmoid to produce the click probability.

### Training and ensemble

| Setting | Stage 1 | Stage 2 |
|---|---:|---:|
| Optimizer | AdamW | AdamW |
| Learning rate | 1e-3 | 2e-3 |
| Batch size | 128 sequences | 4096 |
| Training limit | 20,000 steps | 12 epochs |
| Other | OneCycleLR, gradient clipping, FP16 on GPU | OneCycleLR, early stopping (patience 3), gradient clipping, FP16 on GPU |

Stage 2 is trained with three random seeds: **2025, 2026 and 2027**. The final test predictions are the mean of the three models' probabilities.

## Repository structure

```text
mmctr-cascade/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── notebooks/
│   └── mmctr_cascade.ipynb
└── docs/
    └── architecture.jpeg
```

## Run the project

The notebook is designed primarily for **Kaggle Notebooks with a GPU**.

1. Download or fork this repository.
2. Open `notebooks/mmctr_cascade.ipynb` in Kaggle (or upload it as a new Kaggle Notebook).
3. In Notebook settings, enable a GPU and Internet access.
4. Run the notebook cells from top to bottom.
5. If the dataset is not attached, the notebook attempts to download `MicroLens_1M_x2`.
6. At the end, the notebook creates:
   - `emb_base.npy` — Stage 1 item embeddings
   - `prediction.csv` — test predictions
   - `prediction.zip` — submission archive

The notebook writes generated files to its current working directory. On Kaggle, download the required outputs from the notebook's **Output** panel.

### Install dependencies

For a local environment, create a virtual environment and install:

```bash
python -m venv .venv
```

Activate it, then run:

```bash
pip install -r requirements.txt
```

Install a PyTorch build compatible with your local CUDA setup if you intend to train with a local NVIDIA GPU. The notebook's dataset download and default paths are Kaggle-oriented; local execution may require adapting the data and output paths.

## Reproducibility and limitations

- The Stage 2 ensemble uses three seeds: 2025, 2026 and 2027.
- The best epoch is selected independently for each seed using validation AUC.
- Training is computationally intensive; a Kaggle GPU is recommended.
- The recorded metrics are from the validation split. They should not be presented as test or leaderboard results.
- The repository contains the notebook and documentation, not the dataset or generated model weights.

## Author

**Fatima Oulqaid**

## License

The source code in this repository is released under the MIT License. The MicroLens dataset remains subject to its own terms and conditions.
