"""
rel_base_nupa_v2 all-pair edge + pair-distance no-sequence trainer.

This variant keeps the all-pair edge embedding and the base/cross distance
matching losses, but disables the explicit clash/repulsion losses through its
config.  It is useful for isolating the effect of richer z_ij geometry from the
effect of steric penalties.
"""

from rna_backbone_design.models.nucleobase_flow_module_rel_v2_allpair_clash_noseq import (
    NucleobaseFlowModuleRelV2AllPairClashNoSeq,
)


class NucleobaseFlowModuleRelV2AllPairNoClashNoSeq(
    NucleobaseFlowModuleRelV2AllPairClashNoSeq
):
    pass
