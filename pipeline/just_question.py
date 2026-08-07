from pipeline.decision import DecisionPipeline


class JustQuestionPipeline(DecisionPipeline):
    """C0: collect one independent decision without intervention."""

    name = "just_question"
    condition = "baseline"
    intervention_kind = None
