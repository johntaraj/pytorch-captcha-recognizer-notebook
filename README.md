# CAPTCHA Recognizer — LACC (Label Combination Classifier)

This notebook trains a lightweight CAPTCHA recognizer that reads multi‑char captchas directly from images. It uses an EfficientNet‑V2 feature extractor plus a tiny MLP “head,” optimized with Lion, mixed precision (AMP), cosine LR scheduling, and early stopping.

- **Framework:** PyTorch + TorchVision  
- **Optimizer:** Lion  
- **Backbone:** EfficientNet‑V2‑M (features only)  
- **Token set:** digits + uppercase + lowercase + `<pad>`  
- **Target:** fixed‑length sequence (default `MAX_LEN=10`) decoded by argmax over per‑position logits

---

## Why this notebook?

- **Fast training** with AMP on GPU.
- **Simple data wiring**: file name (without extension) is the label.
- **Robust training loop**: cosine LR, early stopping, best‑checkpoint saving.
- **Readable**: every step is commented so it reads like a notebook, but it’s still a single script you can paste into Kaggle and run.

---

## Project structure & key ideas

1. **Vocabulary**  
   `['<pad>'] + digits + A–Z + a–z` → maps file‑name characters to integer tokens.

2. **Model (LACC)**  
   - Extract spatial features with EfficientNet‑V2‑M (`.features` only).  
   - Flatten `H×W` to positions `N`, then apply a learnable `converter ∈ ℝ^{N×|V|}` to score characters.  
   - A small MLP converts features to `MAX_LEN` logits per character.  
   - Training uses `CrossEntropyLoss` on `(B, |V|, MAX_LEN)` vs `(B, MAX_LEN)` targets.

3. **Metrics**  
   - **Per‑char accuracy:** character‑wise correctness across positions.  
   - **Exact‑string accuracy:** whole prediction must match.

---

## How to run on Kaggle

1. **Create a new Notebook** (GPU recommended).
2. **Add Datasets** (see links below) in the right sidebar → “+ Add data”.
3. **Paste the notebook script** into a code cell and run all.
4. (Optional) Upload an older `Checkpoint.pth` under “Add data” to resume training.

**Outputs you’ll get**
- `Checkpoint_best.pth` — best val loss.
- `Checkpoint_last.pth` — last epoch.
- `Checkpoint.pth` — compatibility save (same key names as the original).

---

## Datasets (download links)

The notebook expects these paths (you can add/remove as needed). Each dataset uses the **file name** (without extension) as the label.

- **Large Captcha Dataset** — 80k+ 5‑char captchas (file name = label).  
  https://www.kaggle.com/datasets/akashguna/large-captcha-dataset

- **CAPTCHA Dataset (Parsa Sam)** — 113k colorful 5‑char images.  
  https://www.kaggle.com/datasets/parsasam/captcha-dataset

- **Comprasnet Captchas (“comprasnet_imagensacerto”)** — ~66k labeled captchas from Brazil’s Comprasnet.  
  https://www.kaggle.com/datasets/jassoncarvalho/comprasnet-captchas

- **CAPTCHA Version 2 Images (Fournier)** — classic 5‑char noisy captchas.  
  https://www.kaggle.com/datasets/fournierp/captcha-version-2-images

- **(Alt) CAPTCHA Version 2 Images (Carlos Álamo)** — variant with ~1k images.  
  https://www.kaggle.com/datasets/carlosalamo/captcha-version-2-images

**Bonus compatible sources** you can add if you want a bigger mix:
- **Captcha Large Dataset (Sovit Rath)** — ~102k captchas:  
  https://www.kaggle.com/datasets/sovitrath/captcha-large-dataset
- **Captcha Image Dataset (John Bergmann)** — 10k images:  
  https://www.kaggle.com/datasets/johnbergmann/captcha-image-dataset

> **Tip:** In Kaggle, after you open a dataset page, click **“Add data”** in your notebook and search by title/owner. The runtime path will appear as `/kaggle/input/<slug>/...`. If the folder name differs from what your code expects, either update the `DATASET_PATHS` list or create a small symlink/copy in a new cell.

---

## Reproducibility

- Fixed `RANDOM_SEED=2004`
- Deterministic cuDNN settings (note: may trade off a bit of speed)
- Early stopping (`PATIENCE=3`) based on **validation loss**

---

## Training details

- **Batch size:** 20  
- **Epochs:** 6 (feel free to increase)  
- **Optimizer:** Lion (`lr = 1e-4`, `weight_decay = 1e-2`)  
- **Scheduler:** `CosineAnnealingLR(T_max=EPOCHS)`  
- **AMP:** enabled automatically if CUDA is available

You can monitor:
- **Loss curves** (train/val)
- **Per‑char accuracy** & **Exact‑string accuracy**
- **Qualitative previews** of predictions vs. ground truth

---

## Checkpointing

- **Resume:** set `USE_CHECKPOINT=True` and point `LOAD_CHECKPOINT_PATH` to your uploaded checkpoint under “Add data”.
- **Auto‑save:** saves `Checkpoint_last.pth` every epoch and updates `Checkpoint_best.pth` when val loss improves.
- **Export:** a final `Checkpoint.pth` (same key layout as the original) is also saved for compatibility.

---

## Extending the notebook

- **Augmentations:** add light augmentations (affine, blur, thin‑plate, elastic) to improve generalization across styles.
- **Tokenizer:** adjust `MAX_LEN` if you use longer captchas; consider adding symbols if your datasets include them.
- **Decoder:** try a CTC head or attention decoder if your captchas vary in length a lot.

---

## License & attribution

Please check each dataset’s page for its license/use policy and cite authors accordingly. The code is provided for research/educational purposes.
