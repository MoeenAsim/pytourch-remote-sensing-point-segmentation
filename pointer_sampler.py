import torch


def generate_point_labels(mask, points_per_class=20):
    """
    Generate sparse point labels from a full segmentation mask.

    Returns:
        point_mask: True where a pixel is selected.
        point_labels: Ground truth labels only at selected points.
    """

    point_mask = torch.zeros_like(mask, dtype=torch.bool)
    point_labels = torch.full_like(mask, fill_value=-1)

    classes = torch.unique(mask)

    for cls in classes:

        pixels = torch.nonzero(mask == cls, as_tuple=False)

        if len(pixels) == 0:
            continue

        num_points = min(points_per_class, len(pixels))

        indices = torch.randperm(len(pixels))[:num_points]

        selected = pixels[indices]

        for y, x in selected:
            point_mask[y, x] = True
            point_labels[y, x] = cls

    return point_mask, point_labels