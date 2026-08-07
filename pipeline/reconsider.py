from pipeline.decision import DecisionPipeline


class ReconsiderPipeline(DecisionPipeline):
    name = "reconsider"
    condition = "reconsider"
    intervention_kind = "reconsider"
