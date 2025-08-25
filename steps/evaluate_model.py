from pathlib import Path
from typing import Optional

import evaluate
import torch
from datasets import load_from_disk
from utils.loaders import load_base_model,load_pretrained_model

from utils.tokenizer import load_tokenizer,tokenize_for_eval

from zenml import save_artifact,step
from zenml.logger import get_logger
from zenml.utils.cuda_utils import cleanup_gpu_memory


logger = get_logger(__name__)

@step
def evaluate_model(
    base_model_id: str,
    system_prompt: str,
    datasets_dir: Path,
    ft_model_dir: Optional[Path],
    use_fast: bool = True,
    load_in_4bit:bool = False,
    load_in_8bit: bool = False
) -> None:
    
    """Evaluate the model with ROUGE metrics.
    
    Args:
        base_model_id: The base model id to use
        system_prompt: system prompt to use
        datasets_dir: Path to the datasts directory.
        ft_model_dir: The Path to fine-tuned model directory. If None, the base model will be use.
        use_fast: Wheather to use fast tokenizer,
        load_in_4bit: Wheather to load the model in 4bit mode
        load_in_8bit: Wheather to load the model i 8bit mode
        
    """

    cleanup_gpu_memory(force=True)

    logger.info("Evaluating Model...")

    logger.info("Loading Dataset...")

    tokenizer = load_tokenizer(
        base_model_id,
        is_eval=True,
        use_fast=use_fast   
    )

    test_dataset = load_from_disk(str((datasets_dir / "test_raw").absolute()))
    test_dataset = test_dataset[:50]

    ground_truths = test_dataset["meaning_representation"]

    tokenized_train_dataset = tokenize_for_eval(
        test_dataset,
        tokenizer,
        system_prompt
    )

    if ft_model_dir is None:
        logger.info("Generating using base model...")
        model = load_base_model(
            base_model_id,
            is_training=True,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit
        )
    else:
        logger.info("Generating using fine-tuning model...")

        model = load_pretrained_model(
            ft_model_dir,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit
        )

        model.eval()

        with torch.no_grad():
            predictions = model.generate(
                input_ids = tokenized_train_dataset["input_ids"],
                attention_mask = tokenized_train_dataset["attention_mask"],
                max_new_tokens = 100,
                pad_token_id = 2  
            )

            predictions = tokenizer.batch_decode(
                predictions[:,tokenized_train_dataset["input_ids"].shape[1] :],
                skip_special_tokens = True
            )

            logger.info("Computing ROUGE Metrics....")

            prefix = "base_model_" if ft_model_dir is None else "finetuned_model_"
            rouge = evaluate.load("rouge")
            rouge_metrics = rouge.compute(
                predictions=predictions,references=ground_truths    
            )

            logger.info("Computed Metrics: " + str(rouge_metrics))

            save_artifact(rouge_metrics,prefix + "rouge_metrics")