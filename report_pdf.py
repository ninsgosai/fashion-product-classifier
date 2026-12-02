"""Build the technical report from outputs/metrics.json. No invented numbers."""

import json
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "outputs" / "metrics.json"
PDF_PATH = ROOT / "report.pdf"


class Report(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"AI-assisted reference. Not a course-compliance claim.  {self.page_no()}", align="C")

    def heading(self, text, size=13):
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", size)
        self.multi_cell(self.epw, 7, text)
        self.ln(1)

    def body(self, text):
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "", 10)
        self.multi_cell(self.epw, 5, text)
        self.ln(1)

    def row(self, cells, widths, bold=False):
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B" if bold else "", 8)
        for text, width in zip(cells, widths):
            self.cell(width, 6, str(text)[:42], border=1)
        self.ln()


def fmt(value, digits=4):
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main():
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    models = metrics["models"]
    pdf = Report(format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(14, 14, 14)
    pdf.add_page()
    pdf.heading("Hybrid Autoencoders for Fashion-MNIST Classification", 16)
    pdf.body(
        "Track C capstone reference. This PDF is a single-column technical note with IEEE-style sections. "
        "It is not an official IEEE or ACM LaTeX manuscript. Every number below is read from outputs/metrics.json "
        "after the CPU training run. This document was produced with AI assistance. Submitting it as unaided student work "
        "would not satisfy a plagiarism rule."
    )
    pdf.heading("1. Introduction", 13)
    pdf.body(
        "The question in this track is whether a representation learned by reconstructing Fashion-MNIST images is a better "
        "starting point for classification than pixels alone. Fashion-MNIST has 70,000 grayscale 28 by 28 images in 10 clothing "
        "classes (Xiao, Rasul, and Vollgraf, 2017). The official 60,000 training images are split, stratified by class, into "
        "42,000 train, 9,000 validation, and 9,000 holdout images. The official 10,000-image test set is not used for training "
        "or for choosing checkpoints. Checkpoints are chosen by validation reconstruction MSE for autoencoders and by validation "
        "macro F1 for classifiers."
    )
    pdf.body(
        "The practical setting is low stakes: a wrong clothing label is not a medical or identity decision. The anomaly experiment "
        "uses synthetic Gaussian corruption, not a real out-of-distribution collection."
    )
    pdf.heading("2. Literature", 13)
    pdf.body(
        "Hinton and Salakhutdinov (2006) showed that a deep autoencoder can learn a compact code that supports later recognition. "
        "Vincent, Larochelle, Bengio, and Manzagol (2008) trained denoising autoencoders to reconstruct a clean input from a corrupted "
        "one, so the code has to ignore the corruption. Kingma and Welling (2014) added a KL term so the latent distribution stays close "
        "to a standard normal; the classifier in this project reads the mean of that distribution, not a random sample. Rifai, Vincent, "
        "Muller, Glorot, and Bengio (2011) penalized the Frobenius norm of the encoder Jacobian. The run here uses a one-vector Hutchinson "
        "estimate of that norm, not the full Jacobian. Selvaraju et al. (2017) introduced Grad-CAM, which is applied to the baseline CNN."
    )
    pdf.body(
        "This report does not quote a Fashion-MNIST leaderboard number. A comparison with published state-of-the-art accuracy would need "
        "a source checked at writing time, and none was copied into the metrics file."
    )
    pdf.heading("3. Method", 13)
    pdf.body(
        "Pixels are scaled to [0, 1] with ToTensor and are not standardized further. The vanilla autoencoder is 784-512-128-32 and a "
        "symmetric decoder with ReLU hidden layers, a linear latent layer, and a sigmoid output. The convolutional encoder uses three "
        "stride-2 convolutions, kernel 3 and padding 1, so the map goes 28 to 14 to 7 to 4. The 128 by 4 by 4 map has 2,048 values. "
        "The decoder's first layer is Linear(latent, 2048), then a reshape, then transposed convolutions with output padding 0, 1, and 1 "
        "so the spatial sizes return to 7, 14, and 28. A decoder that used Linear(latent, 128) would not match this map."
    )
    pdf.body(
        "The VAE uses the same convolutional trunk and two linear heads for the mean and log-variance. The training loss is mean pixel MSE "
        "plus beta times the mean KL, with beta = 1. KL is -0.5 times the mean of 1 + log-variance - mean^2 - exp(log-variance). "
        "Validation selection uses the reconstruction from the mean, so a sampling draw does not decide the checkpoint. "
        "The contractive model is the vanilla autoencoder. Its penalty is the mean square of the input gradient of (latent dot a random vector), "
        "scaled by lambda = 1e-4. The checkpoint is still chosen by clean validation MSE."
    )
    pdf.body(
        "The baseline classifier is Conv(32)-BatchNorm-ReLU-Pool, Conv(64)-BatchNorm-ReLU-Pool, Linear(256), Dropout(0.5), Linear(10). "
        "A second copy uses cosine annealing over the same eight epochs. Frozen-encoder heads are Linear(latent, 256), ReLU, Dropout, Linear(10). "
        "The encoder weights stay fixed while the head trains. The best frozen head, by validation macro F1, is then fine-tuned end to end at "
        "learning rate 1e-4. A semi-supervised pair trains the baseline CNN and a frozen conv-32 head on a stratified 10 percent of the 42,000 "
        "training images (4,200 labels) and evaluates both on the same 9,000-image holdout."
    )
    pdf.body(
        "Adam uses learning rate 0.001. Classifiers use weight decay 1e-4. Autoencoders use weight decay 0. The class set is balanced, so "
        "class weights would be about 1 and were not applied. Training is CPU only, two threads, and DataLoader workers are 0. Seed 42 fixes "
        "the split and the initial weights of each run."
    )
    pdf.add_page()
    pdf.heading("4. Results", 13)
    widths = (42, 22, 28, 22, 28, 36)
    pdf.row(["Model", "Latent", "Holdout MSE", "Minutes", "Best epoch", "Use"], widths, bold=True)
    ae_names = [
        "vanilla_ae_32",
        "conv_ae_16",
        "conv_ae_32",
        "conv_ae_64",
        "denoising_ae_32",
        "vae_32",
        "contractive_ae_32",
    ]
    uses = {
        "vanilla_ae_32": "dense baseline",
        "conv_ae_16": "small bottleneck",
        "conv_ae_32": "primary conv code",
        "conv_ae_64": "wider bottleneck",
        "denoising_ae_32": "noise-robust code",
        "vae_32": "KL-regularized mean",
        "contractive_ae_32": "Jacobian penalty",
    }
    for name in ae_names:
        row = models[name]
        pdf.row(
            [name, row["latent_dim"], fmt(row["holdout_mse"], 5), fmt(row["minutes"], 2), row["best_epoch"], uses[name]],
            widths,
        )
    pdf.ln(2)
    pdf.body(
        "Holdout MSE is the mean squared error per pixel on the 9,000 images that were not used to train or to pick the checkpoint. "
        "Denoising validation MSE is measured on a fixed Gaussian corruption (std 0.5) against the clean image, so it is not comparable "
        "to the clean-reconstruction MSEs of the other autoencoders."
    )
    pdf.row(["Classifier", "Holdout F1", "Official acc", "Val F1", "Minutes", "ms/image"], widths, bold=True)
    clf_names = sorted(name for name, row in models.items() if row["kind"] == "classifier")
    for name in clf_names:
        row = models[name]
        pdf.row(
            [
                name,
                fmt(row["holdout_f1_macro"]),
                fmt(row["official_test_accuracy"]),
                fmt(row["best_val_f1"]),
                fmt(row["minutes"], 2),
                fmt(row["ms_per_image"], 2),
            ],
            widths,
        )
    pdf.ln(2)
    best = metrics["best_classifier_by_holdout_f1"]
    pdf.body(
        f"The classifier with the highest holdout macro F1 is {best} "
        f"({fmt(models[best]['holdout_f1_macro'])}). "
        f"Its official-test accuracy is {fmt(models[best]['official_test_accuracy'])}. "
        f"The raw-pixel baseline CNN holdout F1 is {fmt(models['baseline_cnn']['holdout_f1_macro'])}. "
        f"The difference, frozen conv-32 minus baseline, is {fmt(metrics['frozen_conv32_minus_baseline_f1'])} F1. "
        f"The 10-percent-label gap, frozen conv-32 head minus the CNN trained on the same 4,200 labels, is "
        f"{fmt(metrics['semi_frozen_minus_semi_cnn_f1'])} F1. "
        "A positive gap means the learned code helped on this split. A negative gap means the raw-pixel CNN was better. "
        "The target of a 5 or 10 percent accuracy improvement is a course target, not a result this paragraph claims beyond the differences just stated."
    )
    pdf.add_page()
    pdf.heading("4b. Every saved run", 13)
    pdf.body(
        "Each row is one directory under outputs/. Minutes are the sum of epoch_seconds in history.csv. "
        "Parameters are the trainable count at construction. Checkpoint bytes are the size of best.pt on disk."
    )
    pdf.row(["Run", "Params", "best.pt MB", "Minutes", "Best epoch", "Selection metric"], widths, bold=True)
    for name, row in models.items():
        metric = row.get("best_val_mse", row.get("best_val_f1"))
        pdf.row(
            [name, row["parameters"], fmt(row["checkpoint_bytes"] / 1e6, 2), fmt(row["minutes"], 2), row["best_epoch"], fmt(metric)],
            widths,
        )
    pdf.ln(2)
    pdf.body(
        "Autoencoder selection uses validation MSE. Classifier selection uses validation macro F1. "
        "The official test accuracy column in the previous table is computed after that choice and is not the selection score."
    )
    for name in ae_names:
        row = models[name]
        pdf.body(
            f"{name}: latent dimension {row['latent_dim']}, holdout MSE {fmt(row['holdout_mse'], 5)}, "
            f"best validation MSE {fmt(row['best_val_mse'], 5)} at epoch {row['best_epoch']}, "
            f"{fmt(row['minutes'], 2)} minutes, {row['parameters']} parameters."
        )
    pdf.add_page()
    pdf.heading("5. Ablations", 13)
    pdf.body(
        f"Bottleneck size for the convolutional autoencoder: latent 16 holdout MSE {fmt(models['conv_ae_16']['holdout_mse'], 5)}, "
        f"latent 32 {fmt(models['conv_ae_32']['holdout_mse'], 5)}, latent 64 {fmt(models['conv_ae_64']['holdout_mse'], 5)}. "
        f"Frozen-head holdout F1 at those sizes is {fmt(models['frozen_conv_16']['holdout_f1_macro'])}, "
        f"{fmt(models['frozen_conv_32']['holdout_f1_macro'])}, and {fmt(models['frozen_conv_64']['holdout_f1_macro'])}."
    )
    pdf.body(
        f"Dropout on the conv-32 head: 0.5 gives holdout F1 {fmt(models['frozen_conv_32']['holdout_f1_macro'])}; "
        f"0.3 gives {fmt(models['frozen_conv_32_drop03']['holdout_f1_macro'])}. "
        f"Constant Adam on the baseline CNN reaches official accuracy {fmt(models['baseline_cnn']['official_test_accuracy'])}; "
        f"cosine annealing reaches {fmt(models['baseline_cnn_cosine']['official_test_accuracy'])}. "
        "Both schedules use eight epochs, so this is a short comparison, not a full learning-rate search."
    )
    pdf.body(
        f"Silhouette on 4,000 holdout points: PCA to 32 dimensions of raw pixels scores {fmt(metrics['silhouette_pca32_pixels'])}; "
        f"the conv-32 codes score {fmt(metrics['silhouette_conv32'])}. "
        f"PCA of the training codes, applied to the holdout, explains {fmt(metrics['pca_variance_ratio'][0])} and "
        f"{fmt(metrics['pca_variance_ratio'][1])} of the code variance in the first two components."
    )
    pdf.add_page()
    pdf.heading("6. Error analysis and anomaly scores", 13)
    pdf.row(["Class", "Conv-32 holdout MSE"], (80, 50), bold=True)
    for name, value in metrics["recon_mse_by_class_conv32"].items():
        pdf.row([name, fmt(value, 5)], (80, 50))
    pdf.ln(2)
    class_bits = ", ".join(
        f"{name} {fmt(value, 5)}" for name, value in metrics["recon_mse_by_class_conv32"].items()
    )
    pdf.body("Mean conv-32 reconstruction MSE by class on the holdout: " + class_bits + ".")
    pdf.body(
        "Confusion matrices and the misclassified grid are in outputs/figures. Shirt, pullover, coat, and T-shirt/top are the classes "
        "that usually share edges and texture in this dataset; the per-class F1 chart is the measurement, and the sentence does not "
        "add a count that is not in the figure files."
    )
    pdf.body(
        f"Anomaly detection uses reconstruction MSE of conv AE 32. Clean holdout images are the negative class. The positive class is the "
        f"same images after Gaussian noise with standard deviation 0.8, clipped to [0, 1], scored against the clean target. "
        f"ROC AUC is {fmt(metrics['anomaly_auc_gaussian_0.8'])}. "
        f"The threshold is the 95th percentile of clean validation errors, {fmt(metrics['anomaly_threshold_val_95'], 5)}. "
        f"At that threshold the holdout false-positive rate is {fmt(metrics['anomaly_fpr_holdout'])} and the corrupted true-positive rate "
        f"is {fmt(metrics['anomaly_tpr_corrupted'])}. The course target of AUC above 0.85 is met only if the measured AUC is above 0.85. "
        "This is a synthetic corruption test, not a test on a different dataset."
    )
    pdf.add_page()
    pdf.heading("6b. Figure index", 13)
    pdf.body(
        "The files below are in outputs/figures. They were written by evaluate.py from the checkpoints. "
        "A figure is not a second measurement; the numbers in this report are the ones in metrics.json."
    )
    for line in (
        "class_distribution.png: class counts in the 42,000 / 9,000 / 9,000 split and the official test set.",
        "sample_images.png: one holdout image from each clothing class.",
        "pixel_histogram.png: pixel-value histogram of the training images after scaling to [0, 1].",
        "baseline_curves.png: training loss, validation loss, and validation macro F1 for both CNNs.",
        "ae_loss_curves.png: training and validation reconstruction loss for every autoencoder.",
        "vanilla_reconstructions.png, conv_reconstructions.png: holdout originals beside reconstructions.",
        "denoising_reconstructions.png: Gaussian std 0.5 input, denoised output, and the clean target.",
        "vae_reconstructions.png: reconstruction from the latent mean, not from a random sample.",
        "latent_pca.png: PCA fit on training conv-32 codes and applied to holdout codes, colored by class.",
        "latent_tsne.png: t-SNE of 2,500 holdout conv-32 codes, perplexity 30, PCA initialization, seed 42.",
        "classification_comparison.png: holdout macro F1 for every classifier.",
        "confusion_baseline.png and confusion_best.png: holdout confusion matrices.",
        "per_class_f1.png: holdout per-class F1 for the baseline CNN and the holdout-F1 winner.",
        "bottleneck_tradeoff.png: latent size against reconstruction MSE and against frozen-head F1.",
        "recon_error_by_class.png: the class means printed in the table above.",
        "anomaly_scores.png and anomaly_roc.png: clean holdout versus Gaussian std 0.8.",
        "misclassified.png: official-test mistakes of the holdout-F1 winner.",
        "semi_supervised.png: full-data models beside the 4,200-label models.",
        "architecture_diagram.png: encoder, 2048-unit reshape, then reconstruction or a classifier.",
        "latent_interpolation.png: eight steps from a T-shirt/top code to a Trouser code.",
        "gradcam.png: true-class Grad-CAM at the baseline CNN's second ReLU.",
        "size_vs_accuracy.png: best.pt megabytes against holdout macro F1.",
    ):
        pdf.body(line)
    pdf.add_page()
    pdf.heading("7. What the measurements support", 13)
    pdf.body(
        "Architectural choice: the convolutional bottleneck width changes reconstruction MSE in the direction recorded in the ablation. "
        "Whether that change also raises classification F1 is the frozen-head row, not an assumption that a lower MSE must classify better. "
        "Regularization: dropout 0.3 versus 0.5 and the contractive penalty are both in the tables. The VAE's KL term changes the code "
        "because the decoder is trained on samples while the classifier reads the mean. "
        "Training strategy: cosine annealing and constant Adam differ by the official accuracies above, on an eight-epoch budget. "
        "Compute: checkpoint sizes and milliseconds per image are in the classifier table. The run used a CPU with two threads so it would "
        "not share a GPU with another job."
    )
    pdf.body(
        "Generalization: official-test accuracy is reported beside holdout F1. The official set was not used to stop training. "
        "Out-of-distribution behavior is only the synthetic noise ROC. Failure cases are the misclassified official-test images saved "
        "for the holdout-F1 winner. Given more time, the same checkpoints can be trained for more epochs because each run saves a resumable "
        "last.pt. An adversarial autoencoder, pruning, quantization, Docker, a web API, and a recorded video were not produced."
    )
    pdf.add_page()
    pdf.heading("8. Ethics and limitations", 13)
    pdf.body(
        "Fashion-MNIST labels describe garments, not people. Deploying the same pipeline on chest X-rays or on photographs of people would "
        "raise consent, error-cost, and demographic-shift questions that this dataset does not answer. The model can be confidently wrong "
        "on look-alike classes. Reconstruction error is not a calibrated probability. The short epoch budgets mean the numbers are results "
        "for this budget, not a claim that training has converged."
    )
    pdf.add_page()
    pdf.heading("9. Conclusion", 13)
    pdf.body(
        "The project trains a vanilla autoencoder, convolutional autoencoders at three bottleneck sizes, a denoising convolutional autoencoder, "
        "a variational autoencoder, and a contractive vanilla autoencoder, then compares frozen heads, a fine-tuned head, a raw-pixel CNN, "
        "and a 10-percent-label pair. The tables in this report are the results. They should be read from metrics.json if this PDF and the "
        "JSON ever disagree; the JSON is the source."
    )
    pdf.add_page()
    pdf.heading("References", 13)
    for line in (
        "G. E. Hinton and R. R. Salakhutdinov, Reducing the dimensionality of data with neural networks, Science, 2006.",
        "D. P. Kingma and M. Welling, Auto-encoding variational Bayes, ICLR, 2014.",
        "S. Rifai, P. Vincent, X. Muller, X. Glorot, and Y. Bengio, Contractive auto-encoders: Explicit invariance during feature extraction, ICML, 2011.",
        "R. R. Selvaraju et al., Grad-CAM: Visual explanations from deep networks via gradient-based localization, ICCV, 2017.",
        "P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol, Extracting and composing robust features with denoising autoencoders, ICML, 2008.",
        "H. Xiao, K. Rasul, and R. Vollgraf, Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms, arXiv:1708.07747, 2017.",
    ):
        pdf.body(line)
    pdf.output(PDF_PATH)
    page_count = len(pdf.pages)
    if page_count < 10 or page_count > 15:
        raise SystemExit(f"report page count {page_count} is outside 10-15")
    print("pages", page_count)


if __name__ == "__main__":
    main()
