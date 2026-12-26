"""Training Loss (how wrong the model's guesses are)

    loss = cross-entropy loss + lambda * haversine loss

Cross-entropy loss penalizes the model for giving a low score to the correct geocell.
Haversine loss penalizes the model for predicting a geocell that is far away from the correct one.

Used by:
    src/geo/train.py    calculates the loss for every batch of photos
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .metrics import haversine_torch


class GeoLoss(nn.Module):
    """The model's loss function (cross-entropy + haversine distance).

    lam (lambda) is a proportion of how much distance counts (final model uses 0.5).
    label_smoothing gives nearby cells partial credit (final model does not use it).
    """
    def __init__(
        self,
        centroids,
        lam=0.1,
        dist_scale_km=1000.0,
        label_smoothing=0.0,
        smoothing_scale_km=2000.0,
    ):
        """Stores the cell centers and settings, and rejects invalid values."""
        super().__init__()
        self.register_buffer("centroids", torch.as_tensor(centroids, dtype=torch.float32))
        self.lam = lam
        self.scale = dist_scale_km  # normalize km so the two terms are comparable
        self.label_smoothing = float(label_smoothing)
        self.smoothing_scale_km = float(smoothing_scale_km)

        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1).")
        if self.smoothing_scale_km <= 0.0:
            raise ValueError("smoothing_scale_km must be positive.")

    def _centroid_unit_vectors(self, device):
        """Turns each cell center into a 3D point on a globe.

        This is used to average the cell centers weighted by the model's predicted probabilities, and gives a 3D point on the unit sphere that represents the predicted location.
        """
        lat = torch.deg2rad(self.centroids[:, 0].to(device))
        lon = torch.deg2rad(self.centroids[:, 1].to(device))
        x = torch.cos(lat) * torch.cos(lon)
        y = torch.cos(lat) * torch.sin(lon)
        z = torch.sin(lat)
        return torch.stack((x, y, z), dim=1)

    def predicted_coords(self, logits):
        """Returns the model's average guess as latitude and longitude.

        It does this by averaging the cell centers on a 3D globe (weighted by confidence) using 
        _centroid_unit_vectors,and then converting the result back to latitude and longitude.
        """
        probs = F.softmax(logits, dim=1)
        unit_vecs = self._centroid_unit_vectors(logits.device) 

        mean_vec = probs @ unit_vecs
        mean_norm = mean_vec.norm(dim=1, keepdim=True).clamp_min(1e-12) 
        mean_vec = mean_vec / mean_norm

        lat = torch.atan2(mean_vec[:, 2], torch.sqrt(mean_vec[:, 0] ** 2 + mean_vec[:, 1] ** 2))
        lon = torch.atan2(mean_vec[:, 1], mean_vec[:, 0])
        return torch.stack((torch.rad2deg(lat), torch.rad2deg(lon)), dim=1)

    def _distance_aware_targets(self, logits, labels, coords):
        """Smooths the targets' labels based on the distance to the true location. (Not just one-hot.)"""
        if self.label_smoothing <= 0.0:
            return None

        num_classes = logits.size(1)

        one_hot = F.one_hot(labels, num_classes=num_classes).to(logits.dtype)
        centroids = self.centroids.to(logits.device)
        cent_lat = centroids[:, 0].unsqueeze(0).expand(labels.numel(), -1)
        cent_lon = centroids[:, 1].unsqueeze(0).expand(labels.numel(), -1)
        true_lat = coords[:, 0].unsqueeze(1).expand(-1, num_classes)
        true_lon = coords[:, 1].unsqueeze(1).expand(-1, num_classes)

        dists_km = haversine_torch(cent_lat, cent_lon, true_lat, true_lon)
        affinity = torch.exp(-dists_km / self.smoothing_scale_km)
        affinity = affinity / affinity.sum(dim=1, keepdim=True).clamp_min(1e-12)

        smoothed = (1.0 - self.label_smoothing) * one_hot + self.label_smoothing * affinity
        smoothed = smoothed / smoothed.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return smoothed

    def forward(self, logits, labels, coords):
        """Returns the total loss, plus a dictionary with each part on its own.
        
        logits: the model's predictions for each geocell
        labels: the correct geocells (with or without smoothing)
        coords: the correct lat/lon coordinates.
        """
        labels = labels.to(device=logits.device, dtype=torch.long)
        coords = coords.to(device=logits.device, dtype=torch.float32)

        if self.label_smoothing > 0.0:
            targets = self._distance_aware_targets(logits, labels, coords)
            l_cls = -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        else:
            l_cls = F.cross_entropy(logits, labels)

        pred = self.predicted_coords(logits)
        l_hav = haversine_torch(pred[:, 0], pred[:, 1], coords[:, 0], coords[:, 1]).mean() / self.scale
        return l_cls + self.lam * l_hav, {
            "cls": l_cls.detach().item(),
            "hav": l_hav.detach().item(),
            "smooth": self.label_smoothing,
        }

    