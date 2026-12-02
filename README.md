# Fashion Product Classifier

AI-assisted reference for the capstone brief. It is not a claim that a plagiarism or AI restriction is satisfied. Do not submit this folder as unaided original work.

Track C on Fashion-MNIST: autoencoders learn a code, then a small head classifies that code. A CNN trained on pixels is the baseline. The GPU is left free for other work. This environment is CPU only.

## Setup

From `D:\AfterQuery`:

```text
py -3 -m venv D:\AfterQuery\venvs\ninad_a6_capstone
D:\AfterQuery\venvs\ninad_a6_capstone\Scripts\python.exe -m pip install --upgrade pip
D:\AfterQuery\venvs\ninad_a6_capstone\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
D:\AfterQuery\venvs\ninad_a6_capstone\Scripts\python.exe -m pip install -r Fashion_Product_Classifier\requirements.txt
```

Fashion-MNIST is downloaded to `%USERPROFILE%\.cache\fashion_mnist`. It is not part of the zip.

## Train

```text
set CUDA_VISIBLE_DEVICES=
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
D:\AfterQuery\venvs\ninad_a6_capstone\Scripts\python.exe -u run_all.py
```

Run the same command again to resume. A finished run whose config matches is skipped. Each epoch appends `outputs/<run>/history.csv` and writes `last.pt`. `best.pt` is the best validation MSE (autoencoders) or the best validation macro F1 (classifiers).

Budgets in `config.py`: autoencoders 10 epochs, contractive 8, classifiers 8, fine-tune 6. Batch 128. Adam learning rate 0.001. Classifier weight decay 1e-4.

Measured first epoch of `baseline_cnn` on this machine: 32.8 seconds, training loss 0.4978, validation loss 0.3317, validation accuracy 0.878, validation macro F1 0.878. The in-run estimate for the remaining seven epochs of that model was about 229 seconds. Later models are not promised to match that epoch time.

## Evaluate and documents

```text
D:\AfterQuery\venvs\ninad_a6_capstone\Scripts\python.exe evaluate.py
D:\AfterQuery\venvs\ninad_a6_capstone\Scripts\python.exe report_pdf.py
D:\AfterQuery\venvs\ninad_a6_capstone\Scripts\python.exe slides.py
D:\AfterQuery\venvs\ninad_a6_capstone\Scripts\python.exe predict.py --index 0
```

`report_pdf.py` and `slides.py` read `outputs/metrics.json`. The notebook only reads saved files.

## What the run contains

- Vanilla, convolutional (latent 16, 32, 64), denoising, variational, and contractive autoencoders.
- Baseline CNN with constant Adam and with cosine annealing.
- Frozen-encoder heads, a dropout 0.3 versus 0.5 comparison, one fine-tune, and a 10% labeled comparison.
- Figures under `outputs/figures`. Weights under `outputs/<run>/best.pt`.

## What was not produced

No video, no cloud URL, no Docker image, no REST API, no adversarial autoencoder, no pruning or quantization. `demo_script.md` is the narration. There is no Google Drive link. The zip must stay under 50 MB, so it includes each run's `best.pt` and leaves out `last.pt`. Those resumable files stay on disk under `outputs/<run>/`.

Measured tables belong in `outputs/metrics.json` and in `report.pdf`. The sample below is copied from that JSON after the finished CPU run.

| Model | Holdout result | Official accuracy |
| --- | --- | --- |
| vanilla_ae_32 | MSE 0.01184 | — |
| conv_ae_16 / 32 / 64 | MSE 0.01111 / 0.00840 / 0.00684 | — |
| denoising_ae_32 | noisy-to-clean MSE 0.01667 | — |
| vae_32 | MSE 0.06536 | — |
| contractive_ae_32 | MSE 0.01243 | — |
| baseline_cnn | macro F1 0.9149 | 0.9065 |
| baseline_cnn_cosine | macro F1 0.9232 | 0.9189 |
| frozen_conv_64 | macro F1 0.8830 | 0.8770 |
| finetune_frozen_conv_64 | macro F1 0.8902 | 0.8843 |
| semi_cnn_10pct | macro F1 0.8736 | 0.8678 |
| semi_frozen_conv32_10pct | macro F1 0.8291 | 0.8270 |

The highest holdout macro F1 is `baseline_cnn_cosine`. Frozen conv-32 minus the baseline CNN is -0.0410 F1. On 4,200 labels, the frozen conv-32 head minus the CNN is -0.0445 F1. Anomaly ROC AUC on Gaussian noise of standard deviation 0.8 is 0.9998. That score is synthetic corruption of the same images, not a second dataset. `report.pdf` is 10 pages. `slides.pdf` is 16 slides. `outputs/figures` has 25 PNGs.
