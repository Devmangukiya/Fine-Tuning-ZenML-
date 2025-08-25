from typing import TYPE_CHECKING,Dict

from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments
)

from zenml import get_step_context

if TYPE_CHECKING:
    from accelerate import Accelerator


class ZenMLCallback(TrainerCallback):
    """CallBack that logs metrics to ZenML."""

    def __init__(self,accelerator: "Accelerator"):
        self.accelerator = Accelerator

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: Dict[str,float],
        **kwargs
    ):
        """Log metrics to the ZenML model version as metadata.
        
        Args:
            args: the training Arguments.
            state: the trainer state.
            control: the trainer control
            metrics: the metrics to log.
        """

        try:
            if self.accelerator is None or self.accelerator.is_main_process:
                context = get_step_context()
                context.model.log_metadata(
                    {
                        f"step_{state.global_step}_eval_metrics": metrics,
                    }
                )

        except RuntimeError:
            ## IF we cannot get the context, sliently pass
            return
    
    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs
    ):
        
        # TODO: add ability to save model checkpoints here, will likely get reduant with mounts.
        pass
