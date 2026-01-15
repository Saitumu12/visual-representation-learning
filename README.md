# Visual Perception & Representation Learning (CNN Autoencoder)

This repo trains a convolutional autoencoder on MNIST to learn compact visual representations ("latent embeddings").
It then evaluates those representations via:
- reconstruction quality (MSE + saved recon grid)
- embedding visualization (PCA / t-SNE)

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Train (creates outputs/run_<timestamp>/)
python -m src.train --epochs 10 --latent-dim 32

# Evaluate & save reconstructions
python -m src.eval --run-dir outputs/run_<timestamp> --num-samples 32

# Visualize embeddings (t-SNE)
python -m src.viz --run-dir outputs/run_<timestamp> --max-points 5000 --method tsne
```

## What to put on a resume

**Visual Perception & Representation Learning (PyTorch)**
- Trained a CNN autoencoder to learn compact visual embeddings directly from pixels
- Evaluated representation quality using reconstruction loss and embedding visualization (PCA/t-SNE)
- Built a clean, reproducible training pipeline with checkpoints and saved artifacts
