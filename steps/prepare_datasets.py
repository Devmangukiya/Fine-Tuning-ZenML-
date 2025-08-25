from functools import partial
from pathlib import Path

from materializers.directory_materializer import DirectoryMaterializer
from typing_extensions import Annotated
from utils.tokenizer import generate_and_tokenize_prompt,load_tokenizer

from zenml import log_metadata, step
from zenml.materializers import BuiltInMaterializer
from zenml.utils.cuda_utils import cleanup_gpu_memory


@step(output_materializers=[DirectoryMaterializer,BuiltInMaterializer])
def prepare_data(
    base_model_id: str,
    system_prompt: str,
    dataset_name: str = "gem/viggo",
    use_fast: bool = True
) -> Annotated[Path,"dataset_dir"]:
    """Prepare the datasets for fine-tuning
    
    Args:
        base_model_id: The base Model id to use.
        system_prompt: The system prompt to use
        dataset_name: The name of the dataset to use
        use_fast: wheather to use the fast tokenizer
    
    Returns:
        The Path to the datasets directory.
    """

    from datasets import load_dataset

    cleanup_gpu_memory(force=True)

    log_metadata(
        {
            "system_prompt": system_prompt,
            "base_model_id": base_model_id
        },
        infer_model=True
    )


    tokenizer = load_tokenizer(base_model_id,False,use_fast)

    gen_and_tokenize = partial(
        generate_and_tokenize_prompt,
        tokenizer = tokenizer,
        system_prompt=system_prompt
    )

    train_dataset = load_dataset(
        dataset_name,
        split= "train",
        trust_remote_code=True
    )

    tokenized_train_dataset = train_dataset.map(gen_and_tokenize)

    eval_dataset = load_dataset(
        dataset_name,
        split = "validation",
        trust_remote_code=True
    )

    tokenized_val_dataset = eval_dataset.map(gen_and_tokenize)

    test_dataset = load_dataset(
        dataset_name,
        split = "test",
        trust_remote_code=True
    )

    datasets_path = Path("datasets")

    tokenized_train_dataset.save_to_disk(
        str((datasets_path / "train").absolute())
    )

    tokenized_val_dataset.save_to_disk(
        str((datasets_path / "val").absolute())
    )

    test_dataset.save_to_disk(
        str((datasets_path / "test_raw").absolute())
    )

    return datasets_path