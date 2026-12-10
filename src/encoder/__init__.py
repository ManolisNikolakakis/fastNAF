from .hashencoder import HashEncoder
from .gaussff import GaussFFEncoder


def get_encoder(encoding, input_dim=3, num_levels=16, level_dim=2, base_resolution=16, log2_hashmap_size=19,
                embedding_size=256, scale=4.0):
    if encoding == "hashgrid":
        return HashEncoder(input_dim=input_dim, num_levels=num_levels, level_dim=level_dim,
                           base_resolution=base_resolution, log2_hashmap_size=log2_hashmap_size)
    if encoding == "gaussff":
        return GaussFFEncoder(input_dim=input_dim, embedding_size=embedding_size, scale=scale)
    raise ValueError(f"unknown encoding {encoding}")
