from steps.evaluate_model import evaluate_model
from steps.finetune import finetune
from steps.log_metadata import log_metadata_from_step_artifact
from steps.prepare_datasets import prepare_data
from steps.promote import promote

from zenml import pipeline

@pipeline
def llm_peft_full_finetune(
    system_prompt: str,
    base_model_id: str,
    use_fast: bool = True,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False
):
    

    """pipeline for finetuning an LLM with PEFT.
    
    It will Run the following steps:
    
    - prepare_datasets: prepare the datasets and tokenize them
    - finetune: finetune the model
    - evaluate_model: Evaluate the model
    - promote: Promote the model to the target stage if it passes the evaluation"""

    if not load_in_4bit and not load_in_8bit:
        raise ValueError("At least one of 'load_in_4bit' and 'load_in_8bit' must be True.")
    
    if load_in_4bit and load_in_8bit:
        raise ValueError("Only one of 'load_in_4bit' and 'load_in_8bit' can be true..")
    

    dataset_dir = prepare_data(
        base_model_id = base_model_id,
        system_prompt = system_prompt,
        use_fast = use_fast
    )

    evaluate_model(
        base_model_id,
        system_prompt,
        dataset_dir,
        None,
        use_fast = use_fast,
        load_in_4bit = load_in_4bit,
        load_in_8bit = load_in_8bit,
        id = "evaluate_base"
    )

    log_metadata_from_step_artifact(
        "evaluate_base",
        "base_model_rouge_metrics",
        after = ["evaluate_base"],
        id = "log_metadata_evaluation_base"
    )

    ft_model_dir = finetune(
        base_model_id,
        dataset_dir,
        use_fast = use_fast,
        load_in_4bit = load_in_4bit,
        load_in_8bit = load_in_8bit
    )

    evaluate_model(
        base_model_id,
        system_prompt,
        dataset_dir,
        ft_model_dir,
        use_fast = use_fast,
        load_in_4bit = load_in_4bit,
        load_in_8bit = load_in_8bit,
        id = "evaluate_finetuned"
    )

    log_metadata_from_step_artifact(
        "evaluate_finetuned",
        "finetune_model_rouge_metrics",
        after = ["evaluate_finetuned"],
        id = "log_metadata_evaluation_finetuned"
    )

    promote(
        after = [
            "log_metadata_evaluation_finetuned",
            "log_metadata_evaluation_base"
        ]
    )