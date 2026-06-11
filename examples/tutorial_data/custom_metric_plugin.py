"""A user-defined metric, in a form `ei-onset tune --metrics-file` can load.

A plugin file is just a Python module that registers one or more metrics with
``@register`` at import time. Point the CLI at it:

    ei-onset tune examples/tutorial_data \\
        --metric n_thalamic_detections \\
        --metrics-file examples/tutorial_data/custom_metric_plugin.py

Each metric is validated (must be callable as ``metric(result, truth)`` and
return a real number) the moment it registers.
"""

from ei_onset import register


@register("n_thalamic_detections")
def n_thalamic_detections(result, truth):
    """Count how many mapped thalamic channels fired. Higher = more recruited.

    A metric takes a ``DetectionResult`` and a ``GroundTruth`` and returns a
    float (higher = better); return ``float('nan')`` to abstain for a seizure.
    """
    contacts = {c for cs in truth.channel_map.values() for c in cs}
    return float(sum(1 for d in result.detections if d.channel in contacts))
