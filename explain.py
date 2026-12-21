"""Grad-CAM, attention maps and MRI overlays for the 3D ResNet classifiers."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-8


def _normalize(maps):
    """Scale every map in the batch to [0, 1] on its own."""
    flat = maps.flatten(1)
    low = flat.min(1).values.view(-1, *[1] * (maps.dim() - 1))
    high = flat.max(1).values.view(-1, *[1] * (maps.dim() - 1))
    return (maps - low) / (high - low + EPS)


def grad_cam(model, images, layer):
    """Grad-CAM of the predicted class at the output of `layer`.

    The model returns one logit: a positive logit means Spina Bifida (label 1).
    The map explains whichever class was predicted, so a neurotypical prediction
    uses the gradient of the negated logit.

    Returns the logits (B, 1) and maps (B, 1, D, H, W) at the layer's
    resolution, each scaled to [0, 1].
    """
    activations = {}
    handle = layer.register_forward_hook(
        lambda _module, _inputs, output: activations.__setitem__("value", output)
    )
    try:
        with torch.enable_grad():
            logits = model(images)
            sign = torch.where(logits >= 0, 1.0, -1.0)
            (gradients,) = torch.autograd.grad(
                (logits * sign).sum(), activations["value"]
            )
    finally:
        handle.remove()

    weights = gradients.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((weights * activations["value"].detach()).sum(1, keepdim=True))
    return logits.detach(), _normalize(cam)


@torch.no_grad()
def attention_map(model, images):
    """Spatial attention of an AttentionResNet, each map scaled to [0, 1]."""
    _, maps = model.forward_with_attention(images)
    return _normalize(maps)


def upsample(heatmap, size):
    """Trilinear upsampling of one (D, H, W) map to `size`, as a numpy array."""
    tensor = torch.as_tensor(heatmap, dtype=torch.float32)[None, None]
    return F.interpolate(tensor, size=size, mode="trilinear", align_corners=False)[
        0, 0
    ].numpy()


def tissue_shares(heatmap, segmentation, tissue_names):
    """Share of the heatmap's total mass that falls on every tissue label.

    `tissue_names` maps label index -> name; index 0 is the background.
    """
    total = heatmap.sum() + EPS
    return {
        name: float(heatmap[segmentation == index].sum() / total)
        for index, name in tissue_names.items()
    }


VIEWS = ("Sagittal", "Coronal", "Axial")


def orthogonal_slices(volume, center):
    """Sagittal, coronal and axial slices of an RAS volume through `center`."""
    x, y, z = center
    return (
        np.rot90(volume[x, :, :]),
        np.rot90(volume[:, y, :]),
        np.rot90(volume[:, :, z]),
    )


def plot_overlays(cases, title, alpha=0.45, cmap="inferno"):
    """One row per case: three orthogonal slices through the heatmap's peak.

    `cases` is a list of dicts with `image` (D, H, W), `heatmap` (D, H, W, same
    shape, in [0, 1]) and `label` (row title).
    """
    if not cases:
        return None

    fig, axes = plt.subplots(len(cases), 3, figsize=(9, 3 * len(cases)), squeeze=False)
    for row, case in zip(axes, cases):
        center = np.unravel_index(np.argmax(case["heatmap"]), case["heatmap"].shape)
        images = orthogonal_slices(case["image"], center)
        heatmaps = orthogonal_slices(case["heatmap"], center)
        for ax, view, image, heatmap in zip(row, VIEWS, images, heatmaps):
            ax.imshow(image, cmap="gray")
            overlay = ax.imshow(heatmap, cmap=cmap, alpha=alpha, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if ax is row[0]:
                ax.set_ylabel(case["label"], fontsize=9)
            if row is axes[0]:
                ax.set_title(view)

    fig.suptitle(title)
    fig.colorbar(overlay, ax=axes, shrink=0.6, label="Relevance")
    return fig
