"""Fixed budgets for the Track C reference run. Change these only for a new run directory."""

SEED = 42
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
AE_EPOCHS = 10
CLASSIFIER_EPOCHS = 8
FINETUNE_EPOCHS = 6
CONTRACTIVE_EPOCHS = 8
CONTRACTIVE_LAMBDA = 1e-4
VAE_BETA = 1.0
GAUSSIAN_STD = 0.5
LABELED_FRACTION = 0.10
LATENT_DIMS = (16, 32, 64)
PRIMARY_LATENT = 32

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
