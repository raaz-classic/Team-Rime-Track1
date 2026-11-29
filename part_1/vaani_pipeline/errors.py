"""Exceptions raised by the pipeline."""


class PipelineError(RuntimeError):
    """A stage cannot run, for example because a required input is missing."""


class ValidationError(PipelineError):
    """A check on intermediate or final data failed. Nothing further is written."""
