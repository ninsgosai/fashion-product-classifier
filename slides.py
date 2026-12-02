"""Build a 16-slide landscape PDF from outputs/metrics.json."""

import json
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
METRICS = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
MODELS = METRICS["models"]


def n(name, key, digits=3):
    value = MODELS[name][key]
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


class Deck(FPDF):
    def slide(self, title, lines):
        self.add_page()
        self.set_font("Helvetica", "B", 20)
        self.set_x(12)
        self.multi_cell(self.epw, 10, title)
        self.ln(2)
        self.set_font("Helvetica", "", 14)
        for line in lines:
            self.set_x(14)
            self.multi_cell(self.epw - 4, 8, line)
            self.ln(1)


def main():
    pdf = Deck(orientation="L", format="A4")
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(auto=False)
    best = METRICS["best_classifier_by_holdout_f1"]
    slides = [
        ("Track C capstone: autoencoder features for Fashion-MNIST", [
            "AI-assisted reference. Not a claim that the plagiarism rule is satisfied.",
            "Question: does a reconstruction code classify clothing better than raw pixels?",
            "Dataset: Fashion-MNIST, 10 classes, 28 by 28 grayscale.",
        ]),
        ("Problem", [
            "Stage 1 learns a bottleneck without using labels.",
            "Stage 2 trains a classifier on that bottleneck, with the encoder frozen or fine-tuned.",
            "A raw-pixel CNN is the baseline on the same split.",
        ]),
        ("Data split", [
            "Official 60,000 training images, stratified 70/15/15 by class.",
            "42,000 train, 9,000 validation, 9,000 holdout. Seed 42.",
            "Official 10,000 test images are scored once and never select a checkpoint.",
            "Semi-supervised runs use a stratified 4,200-image subset of the training split.",
        ]),
        ("Models", [
            "Vanilla AE 784-512-128-32, sigmoid output.",
            "Conv AE latent 16, 32, and 64. Decoder starts from 2,048 units, not 128.",
            "Denoising conv AE, VAE (classifier reads the mean), contractive vanilla AE.",
            "Baseline CNN and a cosine-annealing twin. Frozen heads and one fine-tune.",
        ]),
        ("Training budget", [
            "CPU, 2 threads, batch 128, Adam learning rate 0.001.",
            "Autoencoders: 10 epochs (contractive: 8). Classifiers: 8. Fine-tune: 6 at 1e-4.",
            "Best autoencoder checkpoint: lowest validation MSE.",
            "Best classifier checkpoint: highest validation macro F1.",
        ]),
        ("Reconstruction", [
            f"Vanilla 32 holdout MSE {n('vanilla_ae_32', 'holdout_mse', 5)} in {n('vanilla_ae_32', 'minutes', 1)} min.",
            f"Conv 16 / 32 / 64 MSE {n('conv_ae_16', 'holdout_mse', 5)} / {n('conv_ae_32', 'holdout_mse', 5)} / {n('conv_ae_64', 'holdout_mse', 5)}.",
            f"VAE 32 MSE {n('vae_32', 'holdout_mse', 5)}. Contractive 32 MSE {n('contractive_ae_32', 'holdout_mse', 5)}.",
            "Denoising MSE is noisy-input to clean-target and is not ranked against the clean models.",
        ]),
        ("Classification", [
            f"Baseline CNN holdout F1 {n('baseline_cnn', 'holdout_f1_macro')} and official accuracy {n('baseline_cnn', 'official_test_accuracy')}.",
            f"Cosine CNN official accuracy {n('baseline_cnn_cosine', 'official_test_accuracy')}.",
            f"Frozen conv-32 holdout F1 {n('frozen_conv_32', 'holdout_f1_macro')}.",
            f"Best holdout F1 model: {best} at {n(best, 'holdout_f1_macro')}.",
        ]),
        ("Does the code help?", [
            f"Frozen conv-32 minus baseline F1: {METRICS['frozen_conv32_minus_baseline_f1']:.4f}.",
            f"On 10% labels, frozen conv-32 head minus CNN: {METRICS['semi_frozen_minus_semi_cnn_f1']:.4f}.",
            "Positive means the code won on that comparison. Negative means the CNN won.",
            "These are this budget's gaps, not a leaderboard claim.",
        ]),
        ("Bottleneck and dropout", [
            f"Frozen F1 at latent 16 / 32 / 64: {n('frozen_conv_16', 'holdout_f1_macro')} / {n('frozen_conv_32', 'holdout_f1_macro')} / {n('frozen_conv_64', 'holdout_f1_macro')}.",
            f"Dropout 0.5 F1 {n('frozen_conv_32', 'holdout_f1_macro')} versus dropout 0.3 F1 {n('frozen_conv_32_drop03', 'holdout_f1_macro')}.",
            "Lower reconstruction error is reported separately from classification F1.",
        ]),
        ("Latent geometry", [
            f"Silhouette, 4,000 holdout points, PCA-32 of pixels: {METRICS['silhouette_pca32_pixels']:.4f}.",
            f"Silhouette of conv-32 codes on the same points: {METRICS['silhouette_conv32']:.4f}.",
            "t-SNE uses 2,500 holdout codes, perplexity 30, PCA init, seed 42.",
            "PCA for the scatter plot is fit on training codes only.",
        ]),
        ("Anomaly scores", [
            "Score: conv-32 reconstruction MSE against the clean image.",
            "Positives: the holdout with Gaussian noise std 0.8, clipped to [0, 1].",
            f"AUC {METRICS['anomaly_auc_gaussian_0.8']:.3f}.",
            f"Validation 95th-percentile threshold {METRICS['anomaly_threshold_val_95']:.5f}.",
            "This is synthetic corruption, not a second dataset.",
        ]),
        ("Errors", [
            "Shirt, coat, pullover, and T-shirt/top are the look-alike group to inspect in the confusion matrix.",
            f"Per-class reconstruction MSE is saved for conv AE 32.",
            f"The mistake grid uses {best} on the official test set.",
            "Grad-CAM is the true-class gradient at the baseline CNN's second ReLU.",
        ]),
        ("Compute", [
            f"Baseline checkpoint {MODELS['baseline_cnn']['checkpoint_bytes'] / 1e6:.2f} MB, {n('baseline_cnn', 'ms_per_image', 2)} ms/image on CPU.",
            f"Frozen conv-32 checkpoint {MODELS['frozen_conv_32']['checkpoint_bytes'] / 1e6:.2f} MB.",
            "No pruning or quantization was run. File size is the checkpoint, not a compressed mobile model.",
        ]),
        ("What was not done", [
            "No adversarial autoencoder.",
            "No Docker image, REST API, or cloud deployment.",
            "No recorded 3-5 minute video. demo_script.md is the narration.",
            "No chest X-ray and no CIFAR-100 run.",
        ]),
        ("Limitations", [
            "Epoch counts are short on purpose so the CPU run can finish.",
            "Fashion-MNIST is balanced and easier than the brief's 101-class image track.",
            "A wrong garment label is low stakes. The same code is not a medical system.",
            "Resume from last.pt if a longer budget is trained later.",
        ]),
        ("Closing", [
            "Read outputs/metrics.json before quoting a number from a slide.",
            "Figures are in outputs/figures. Training logs are history.csv beside each best.pt.",
            "AI-assisted reference. Do not present this folder as unaided original work.",
        ]),
    ]
    for title, lines in slides:
        pdf.slide(title, lines)
    if len(pdf.pages) < 15 or len(pdf.pages) > 20:
        raise SystemExit(f"slide count {len(pdf.pages)}")
    pdf.output(ROOT / "slides.pdf")
    print("slides", len(pdf.pages))


if __name__ == "__main__":
    main()
