from typing import Any,Dict
from zenml import get_step_context, log_metadata,step

@step(enable_cache=False)
def log_metadata_from_step_artifact(
    step_name: str,
    artifact_name: str
) -> None:
    """Log metadata to the model from saved artifacts.
    
    Args:
        step_name: The name of the step
        artifact_name: the name of artifact
    """

    context = get_step_context()
    metadata_dict: Dict[str,Any] = (
        context.pipeline_run.step[step_name].outputs[artifact_name][0].load()
    )

    metadata = {artifact_name: metadata_dict}

    if context.model:
        log_metadata(
            metadata=metadata,
            model_name=context.model.name,
            model_version=context.model.version
        )