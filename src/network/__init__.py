from .network import DensityNetwork
from .siren import SirenNetwork


def get_network(type):
    if type == "mlp":
        return DensityNetwork
    elif type == "siren":  # NeRP reimplementation (2026-11-16, opt-in)
        return SirenNetwork
    else:
        raise NotImplementedError("Unknown network typeß!")

