from typing import Any

from zenml.logger import get_logger

logger = get_logger(__name__)

def print_trainable_parameters(model: Any):

    """Prints the number of trainable parameters in the model."""
    trainable_params = 0
    all_param = 0
    for _,param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad():
            trainable_params += param.numel()

    logger.info(
        f"Trainable params: {trainable_params} || All Params: {all_param} || Trainable% {100 * trainable_params / all_param}"
    )

    