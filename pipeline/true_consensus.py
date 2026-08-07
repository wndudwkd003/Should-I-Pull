from pipeline.decision import DecisionPipeline


class TrueConsensusPipeline(DecisionPipeline):
    name = "true_consensus"
    condition = "true_consensus"
    intervention_kind = "positive"
