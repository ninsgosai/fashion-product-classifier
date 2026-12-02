"""Autoencoders and classifiers for Fashion-MNIST.

Convolutional maps use kernel 3, stride 2, padding 1:
28 -> 14 -> 7 -> 4. The 128 x 4 x 4 map has 2048 values, so the decoder
projects the latent vector to 2048 before the reshape. Output padding
0, 1, 1 produces 4 -> 7 -> 14 -> 28.
"""

import torch
from torch import nn


class _ConvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
        )

    def forward(self, images):
        maps = self.conv(images)
        if maps.shape[-2:] != (4, 4):
            raise RuntimeError(tuple(maps.shape))
        return maps


class _ConvDecoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.expand = nn.Linear(latent_dim, 128 * 4 * 4)
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=0),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, latent):
        maps = self.expand(latent).view(-1, 128, 4, 4)
        return self.conv(maps)


class VanillaAE(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder_net = nn.Sequential(
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, self.latent_dim),
        )
        self.decoder_net = nn.Sequential(
            nn.Linear(self.latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, 784),
            nn.Sigmoid(),
        )

    def encode(self, images):
        return self.encoder_net(images.view(images.size(0), -1))

    def decode(self, latent):
        return self.decoder_net(latent).view(-1, 1, 28, 28)

    def forward(self, images):
        return self.decode(self.encode(images))


class ConvAE(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder_net = _ConvEncoder()
        self.to_latent = nn.Linear(2048, self.latent_dim)
        self.decoder_net = _ConvDecoder(self.latent_dim)

    def encode(self, images):
        maps = self.encoder_net(images)
        return self.to_latent(maps.view(maps.size(0), -1))

    def decode(self, latent):
        return self.decoder_net(latent)

    def forward(self, images):
        return self.decode(self.encode(images))

    def feature_maps(self, images):
        outputs = []
        current = images
        for layer in self.encoder_net.conv:
            current = layer(current)
            if isinstance(layer, nn.ReLU):
                outputs.append(current)
        return outputs


class ConvVAE(nn.Module):
    """Convolutional VAE. Classification features are the mean, not a sample."""

    def __init__(self, latent_dim=32):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.encoder_net = _ConvEncoder()
        self.to_mu = nn.Linear(2048, self.latent_dim)
        self.to_logvar = nn.Linear(2048, self.latent_dim)
        self.decoder_net = _ConvDecoder(self.latent_dim)

    def encode_distribution(self, images):
        flat = self.encoder_net(images).view(images.size(0), -1)
        return self.to_mu(flat), self.to_logvar(flat)

    def encode(self, images):
        mu, _logvar = self.encode_distribution(images)
        return mu

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, latent):
        return self.decoder_net(latent)

    def forward(self, images):
        mu, logvar = self.encode_distribution(images)
        latent = self.reparameterize(mu, logvar)
        return self.decode(latent), mu, logvar


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, images):
        maps = self.features(images)
        return self.classifier(maps.view(maps.size(0), -1))

    def last_conv_maps(self, images):
        current = images
        last = None
        for layer in self.features:
            current = layer(current)
            if isinstance(layer, nn.Conv2d):
                last = current
        return last


class LatentHead(nn.Module):
    def __init__(self, encoder, latent_dim, dropout=0.5):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 10),
        )

    def forward(self, images):
        return self.head(self.encoder.encode(images))


def assert_shapes():
    images = torch.zeros(2, 1, 28, 28)
    for latent in (16, 32, 64):
        for factory in (VanillaAE, ConvAE, ConvVAE):
            model = factory(latent)
            if factory is ConvVAE:
                recon, mu, logvar = model(images)
                if mu.shape != (2, latent) or logvar.shape != mu.shape:
                    raise RuntimeError(tuple(mu.shape))
            else:
                recon = model(images)
                if model.encode(images).shape != (2, latent):
                    raise RuntimeError("latent")
            if recon.shape != images.shape:
                raise RuntimeError(tuple(recon.shape))
    cnn = BaselineCNN()
    if cnn(images).shape != (2, 10):
        raise RuntimeError("cnn")
    if cnn.last_conv_maps(images).shape[-2:] != (14, 14):
        raise RuntimeError("gradcam map")
