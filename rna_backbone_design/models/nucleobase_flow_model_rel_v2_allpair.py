"""
rel_base_nupa_v2 model variant with all-pair edge geometry.

This keeps the original rel_base_nupa_v2 trunk and message-passing contract:
one shared residue-residue edge tensor z is passed to both the backbone IPA
branch and the base-aware NuPA/NFMP branch.  The only architectural change is
the edge embedder used to construct z.
"""

from rna_backbone_design.models.edge_embedder_allpair import EdgeEmbedderAllPair
from rna_backbone_design.models.nucleobase_flow_model_rel_v2 import (
    NucleobaseFlowModelRelV2,
)


class NucleobaseFlowModelRelV2AllPair(NucleobaseFlowModelRelV2):

    def __init__(self, model_conf):
        super().__init__(model_conf)
        self.edge_embedder = EdgeEmbedderAllPair(model_conf.edge_features)
