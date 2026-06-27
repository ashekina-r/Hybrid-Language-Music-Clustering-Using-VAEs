# Hybrid Language Music Clustering Using VAEs

CSE425 Neural Network Course Project - BRAC University

## Project Overview

This repository explores music genre clustering with Variational Autoencoders. The work combines English music from the GTZAN dataset with Bangla tracks, then learns compact latent representations that can be grouped using classical clustering algorithms.

The implementation is organized into three task levels:

- **Easy Task**: A basic VAE trained on MFCC features, followed by K-Means clustering.
- **Medium Task**: A convolutional VAE using Mel-Spectrogram inputs and several clustering techniques.
- **Hard Task**: A multimodal Beta-VAE that brings together audio features and lyric-based text features.

## Repository Layout

```text
project/
|-- src/
|   |-- easy_task.py       # Basic VAE pipeline
|   |-- medium_task.py     # Conv-VAE pipeline
|   |-- hard_task.py       # Multimodal Beta-VAE pipeline
|   |-- config.py          # Shared configuration values
|   |-- vae.py             # Standard VAE model
|   |-- conv_vae.py        # Convolutional VAE model
|   |-- beta_vae.py        # Beta-VAE implementation
|   |-- multimodal_vae.py  # Audio and lyrics VAE model
|   |-- clustering.py      # Clustering algorithms
|   |-- evaluation.py      # Evaluation metrics
|   |-- visualization.py   # t-SNE and UMAP plots
|   |-- features.py        # Audio feature extraction
|   |-- dataset.py         # PyTorch dataset utilities
|   `-- hybrid_dataset.py  # English and Bangla dataset handling
|-- data/                  # Local audio data, ignored by Git
|   |-- raw/
|   `-- processed/
|-- results/               # Generated figures and metric outputs
`-- requirements.txt
```

## Setup

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Add audio files under `data/raw/`, grouped by genre:

```text
data/raw/
|-- genre1/
|   |-- song1.wav
|   `-- song2.wav
|-- genre2/
`-- genre3/
```

## Running the Experiments

Run each task from the `src` directory.

Easy task:

```bash
cd src
python easy_task.py
```

Medium task:

```bash
cd src
python medium_task.py
```

Hard task:

```bash
cd src
python hard_task.py
```

## Feature Sets

- **MFCC**: Used in the easy pipeline with 40 coefficients.
- **Mel-Spectrogram**: Used in the medium and hard pipelines with 128 Mel bands.
- **TF-IDF**: Used for lyric representation in the hard pipeline.

## Clustering Algorithms

The latent features are evaluated with multiple clustering approaches:

- K-Means
- DBSCAN
- Agglomerative Clustering
- Gaussian Mixture Model
- Spectral Clustering

## Evaluation

The project reports both unsupervised and label-based clustering scores.

Unsupervised metrics:

- Silhouette Score
- Calinski-Harabasz Index
- Davies-Bouldin Index

Ground-truth-based metrics:

- Adjusted Rand Index
- Normalized Mutual Information
- Cluster Purity

## Outputs

Generated results are stored in the `results/` directory. These include latent-space plots, clustering comparisons, metric summaries, and saved model artifacts when training produces them.

## Dataset Note

Audio datasets are not included with the repository because of file size and distribution limits. Add the required music files locally inside `data/raw/` before running the full experiments.

---

Ashekina E Rasul  
BRAC University
