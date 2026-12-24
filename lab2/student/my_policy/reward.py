"""Dense search and clearance feedback from the public camera and pick events."""
import torch

import api
from baseline.observation import red_clearance, search_features


def reward(before, actions, info, after):
    """Score one pick per scene. An inactive scene contributes zero."""
    features = search_features(before)
    world = torch.arange(len(actions))
    row = actions.clamp(0, features.size(1) - 1)
    valid = (actions == row) & before["mask"][world, row]
    top, local, _, obstructed = (features[world, row] * valid[:, None]).T
    seen = (api.column(before, "is_red") > 0.5).any(1)
    clear = features[..., 2].bool().any(1)

    # Give partial credit to green blocks just below the highest surface.
    # A wide visible patch is preferable to a thin, occluded fragment.
    height = api.column(before, "height") * api.HEIGHT_SCALE
    peak = height.masked_fill(~before["mask"], 0.).amax(1)
    level = (1 - (peak - height[world, row]) / 0.04).clamp(0, 1)
    patch = (api.cube_sizes(before)[world, row].amin(1) / 0.03).clamp(0, 1)
    search = 2.4 * top + 1.6 * level + 0.6 * patch - 2.4

    # Compare paired finger passages only while the red cube is in view.
    # Losing sight of it after a removal counts as a regression.
    passage_gain = red_clearance(after)[:, 1] - red_clearance(before)[:, 1]
    clearing = 6.0 * local - 1.8 + 3.0 * passage_gain
    progress = torch.where(seen, torch.where(clear, -3.0, clearing), search)

    delivered = info["delivered"]
    removed = info["removed"] & valid
    failed = ~(removed | delivered)
    empty = info["outcome"] == api.OUTCOMES.index("empty_grasp")
    stopped = info["outcome"] == api.OUTCOMES.index("collision_stop")
    value = -0.8 - 0.045 * info["step_time"]
    value += removed * progress + 7.0 * info["newly_revealed"]
    value -= failed * (1.5 + 2.0 * empty + 2.5 * stopped + 3.0 * obstructed)
    value += 26.0 * delivered - 12.0 * (info["done"] & ~delivered)
    return torch.where(info["active"], value, 0.0)
