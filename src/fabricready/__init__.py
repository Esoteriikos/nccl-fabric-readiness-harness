"""fabricready: a few-second collective test for GPU network fabrics.

Runs a short schedule of collectives through a backend (simulated, gloo or
nccl), compares rank pairs against their link class with a false-positive
budget, and names the link or switch that explains the slow pairs.
"""

__version__ = "0.1.0"
