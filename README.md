# DDIM on CIFAR-10

A from-scratch implementation of **Denoising Diffusion Implicit Models (DDIM)** in PyTorch, trained on CIFAR-10 and evaluated with Inception Score and FID.

## Approach
- Small UNet (~3.9M parameters), ε-prediction with MSE loss
- Cosine noise schedule, AdamW with per-step LR scheduling, gradient clipping
- EMA weights for evaluation
- DDIM sampling with configurable steps and η (η = 0 is deterministic)
- Light augmentation: horizontal flips, small random crops; images normalized to [-1, 1]

## Results (50 epochs, 5k generated samples)
| Metric | Value |
|---|---|
| Best validation loss | 0.0677 (epoch 48) |
| Inception Score | 1.55 ± 0.02 |
| FID | ~358 |

A sweep over steps (50/100/200) and η (0.0/0.5/1.0) changed IS/FID only within noise. Training was stable, but at this model size and training length the samples are diverse in colour and texture rather than recognizable objects. A t-SNE of Inception features shows generated samples clustering apart from real data.

## Next steps
Larger UNet, longer training, class-conditioning / classifier-free guidance.

## Run
Open `ddim_cifar10.ipynb` in Jupyter or Google Colab with a GPU (trained on a single T4). CIFAR-10 downloads automatically via torchvision.

Requirements: `torch`, `torchvision`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`.
