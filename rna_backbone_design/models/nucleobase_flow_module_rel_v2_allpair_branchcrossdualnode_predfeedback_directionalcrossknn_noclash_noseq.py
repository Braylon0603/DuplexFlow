"""
Dual-node branch/cross no-clash/no-seq module with predicted feedback and
receiver-specific directional cross KNN.
"""

from omegaconf import OmegaConf

from rna_backbone_design.data.interpolant_rel_base_v2 import InterpolantRelBaseV2
from rna_backbone_design.models.nucleobase_flow_model_rel_v2_allpair_branch_cross_dual_node_predicted_feedback_directional_cross_knn import (
    NucleobaseFlowModelRelV2AllPairBranchCrossDualNodePredictedFeedbackDirectionalCrossKNN,
)
from rna_backbone_design.models.nucleobase_flow_module_rel_v2_allpair_suiteprojected_noclash_noseq import (
    NucleobaseFlowModuleRelV2AllPairSuiteProjectedNoClashNoSeq,
)


class NucleobaseFlowModuleRelV2AllPairBranchCrossDualNodePredFeedbackDirectionalCrossKNNNoClashNoSeq(
    NucleobaseFlowModuleRelV2AllPairSuiteProjectedNoClashNoSeq
):
    def __init__(self, cfg, folding_cfg=None):
        super().__init__(cfg, folding_cfg)
        OmegaConf.set_struct(cfg.model, False)
        cfg.model.use_two_timestep = getattr(cfg.interpolant, "use_two_timestep", False)
        cfg.model.alpha = getattr(cfg.interpolant, "alpha", 0.5)
        OmegaConf.set_struct(cfg.model, True)
        self.model = (
            NucleobaseFlowModelRelV2AllPairBranchCrossDualNodePredictedFeedbackDirectionalCrossKNN(
                cfg.model
            )
        )
        self.interpolant = InterpolantRelBaseV2(cfg.interpolant)
