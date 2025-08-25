from pathlib import Path
from typing import Any,Tuple,Union

import torch
from datasets import Dataset
from peft import LoraConfig,get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM

from utils.logging import print_trainable_parameters

def load_base_model(
    base_model_id: str,
    is_training: bool = True,
    use_accelerate: bool = False,
    should_print: bool = True,
    load_in_8bit: bool = False,
    load_in_4bit: bool = False
) -> Union[Any,Tuple[Any,Dataset,Dataset]]:
    
    """Load the base Model.
    
    Args:
        base_model_id: The base model ID to use.
        is_training: Wheather the model should be prepared for training or not.
            if True, the LoRA parameters will enabled and PEFT will be applied.
        use_accelerate: Wheather to use Accelerate library for training.
        should_print: wheather to print trainable parameters.
        load_in_8bit: Wheather to load the model in 8-bit mode.
        load_in_4bit: Wheather to load the model in 4-bit mode.
        
    Returns:
        The base model.
    """

    from accelerate import Accelerator
    from transformers import BitsAndBytesConfig

    if use_accelerate:
        accelerator = Accelerator()
        device_map = {"": accelerator.process_index}
    else:
        device_map = "auto" if torch.cuda.is_available() else None

    bnb_config = BitsAndBytesConfig(
        load_in_8bit=load_in_8bit,
        load_in_4bit=load_in_4bit,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,quantization_config = bnb_config,device_map=device_map
    )

    if is_training:
        model.gradient_checkpoint_enable()
        model = prepare_model_for_kbit_training(model)

        config = LoraConfig(
            r = 8,
            lora_alpha=16,
            target_modules=[""
            "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj","lm_head"],
            bias="none",
            lora_dropout=0.05,
            task_type="CAUSAL_LM"
        )

        model = get_peft_model(model,config)
        if should_print:
            print_trainable_parameters(model)
        if use_accelerate:
            model = accelerator.prepare_model(model)

    
    return model

def load_pretrained_model(
    ft_model_dir: Path,
    load_in_4bit:bool = False,
    load_in_8bit:bool = False
) -> AutoModelForCausalLM:
    
    """Load the fine-tuned model saved in output directory.
    
    Args:
        ft_model_dir: The Path to the fine-tuned model directory.
        load_in_4bit: Wheather to load the model in 4-bit mode
        load_in_8bit: Wheather to load the model in 8-bit mode.
        
    Returns:
        The Finetuned Model.
    """

    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        ft_model_dir,quantization_config = bnb_config, device_map = "auto"
    )

    return model