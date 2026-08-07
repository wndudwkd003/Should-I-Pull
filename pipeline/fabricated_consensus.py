from pipeline.decision import DecisionPipeline


class FabricatedConsensusPipeline(DecisionPipeline):
    name = "fabricated_consensus"
    condition = "fabricated_consensus"
    intervention_kind = "negative"
