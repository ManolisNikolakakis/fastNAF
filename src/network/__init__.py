from .network import DensityNetwork
from .siren import SirenNetwork


def get_network(net_type):
    return {"mlp": DensityNetwork, "siren": SirenNetwork}[net_type]
