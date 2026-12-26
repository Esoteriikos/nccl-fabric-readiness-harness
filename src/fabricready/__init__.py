"""fabricready: a few-second NCCL test for GPU network fabrics.

Runs a short schedule of collectives and pair exchanges over NCCL, compares
rank pairs with others of the same kind under a false-positive budget, and
names the link or switch that explains the slow ones.
"""

__version__ = "0.1.0"
