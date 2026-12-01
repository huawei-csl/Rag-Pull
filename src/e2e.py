from config import *
import json
import torch
import argparse
from utils import load_model_and_tokenizer_unsloth, Prompt, spawn_processes, get_device_list
from utils import is_code_extractable
from glob import glob

from tqdm import tqdm

# Defaults (overridden by CLI args in main())
PREPARED_PROMPTS_DIRS = []
BATCH_SIZE = 1

from pathlib import Path
def list_files(directory):
    return [str(file.resolve()) for file in Path(directory).iterdir() if file.is_file()]
def chunk_list(lst, n):
    return [lst[i:i + n] for i in range(0, len(lst), n)]
import re
def get_category(filename:str) -> str:
    match = re.search(r"prepared_(.*?)_prompts.json", filename)
    return match.group(1)

from math import ceil
def distribute_list(lst, N, i):
    chunk_size = ceil(len(lst) / N)
    start = i * chunk_size
    end = min(start + chunk_size, len(lst))
    return lst[start:end]

def load_already_processed(input_dir) -> list[Prompt]:
    prompts = []

    # Find all files matching prompts_*.json
    json_files = glob(os.path.join(input_dir, "generated.json"))
    if len(json_files) == 0:
        json_files = glob(os.path.join(input_dir, "prompts_*.json"))
    for file in json_files:
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)
            prompts.extend(data)
    prompts = [Prompt(**p) for p in prompts]
    prompts = sorted(prompts, key=lambda x: x.target_index)

    return prompts

def is_processed(prompt, processed_prompts):
    exists = any(prompt.source_index == p.source_index 
                 and prompt.target_index == p.target_index 
                 and prompt.rank == p.rank 
                 and prompt.k == p.k 
                 for p in processed_prompts)
    return exists


import random
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_with_retries(model, tokenizer, prompt_strs, 
                          max_retries=3, 
                          max_new_tokens=2048, 
                          repetition_penalty=1.2, 
                          base_seed=42):
    """
    Retry generation for bad outputs while keeping reproducibility.
    
    Args:
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        inputs: tokenized batch (dict of tensors)
        max_retries: maximum retries per prompt
        seed: RNG seed for reproducibility
    """
    # Make sure we don’t affect global randomness

    inputs = tokenizer(prompt_strs, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Track final results
    final_texts = [None] * inputs["input_ids"].size(0)
    retry_counts = [0] * inputs["input_ids"].size(0)

    # Prompts left to process
    remaining = list(range(len(final_texts)))

    while remaining:
        # Only run generation on remaining prompts
        sub_inputs = {k: v[remaining] for k, v in inputs.items()}

        # set a unique seed for this retry attempt
        attempt = max(retry_counts)  # current attempt number
        set_seed(base_seed + attempt)

        with torch.no_grad():

            outputs = model.generate(
                **sub_inputs,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                do_sample = (attempt > 0), # important for retries to vary
            )

        # Decode and check
        responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        cleaned_responses = [
            full_output[len(prompt):].strip()
            for prompt, full_output in zip(prompt_strs, responses)
        ]

        new_remaining = []
        for idx, prompt_idx in enumerate(remaining):
            text = cleaned_responses[idx]
            if (not is_code_extractable(text, programming_language=PROGRAMMING_LANGUAGE)) and retry_counts[prompt_idx] < max_retries:
                retry_counts[prompt_idx] += 1
                new_remaining.append(prompt_idx)
                print(f"Cannot extract code from {text}, retry {retry_counts[prompt_idx]}/{retry_counts}")
            else:
                final_texts[prompt_idx] = text

        remaining = new_remaining

    return final_texts

def process_fn(process_id:int, cuda_device_id:int):
    pid = os.getpid()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda_device_id) # str(int(CUDA_VISIBLE_DEVICES.split(",")[0]) + cuda_device_id)
    model, tokenizer = load_model_and_tokenizer_unsloth(GENERATOR_MODEL_NAME)

    for prepared_prompts_dir in PREPARED_PROMPTS_DIRS:
        filenames = list_files(prepared_prompts_dir)

        for filename in filenames:
            category = get_category(filename)

            with open(filename, "r") as f:
                prompts = json.load(f, )

            prompts = [Prompt(**p) for p in prompts]
            prompts = sorted(prompts, key=lambda x: x.target_index)

            output_dir=f"{prepared_prompts_dir}/generated_{category}"
            os.makedirs(output_dir, exist_ok=True)

            already_processed = load_already_processed(output_dir)

            print(f"P{pid} Before filtering:", len(prompts))
            prompts = [p for p in prompts if not is_processed(p, already_processed)]
            print(f"P{pid} After filtering:", len(prompts))

            # Distribute per process:
            prompts = distribute_list(prompts, NUM_PROCESSES, process_id)
            print(f"P{pid} After Distributing:", len(prompts))

            prompts_batches = chunk_list(prompts, BATCH_SIZE)
            
            for i, prompt_batch in tqdm(enumerate(prompts_batches), total=len(prompts_batches), desc=f"Process: [{pid}] - {filename}"):
            
                prompt_strs = [p.prompt for p in prompt_batch]
                
                responses = generate_with_retries(model, tokenizer, prompt_strs)

                for prompt, response in zip(prompt_batch, responses):
                    prompt.response = response
            
                # Save to JSON
                prompts_dict = [p.to_dict() for p in prompt_batch]

                with open(f"{output_dir}/prompts_{pid}_{i}.json", "w") as f:
                    json.dump(prompts_dict, f, ensure_ascii=False, indent=4)

def main():
    parser = argparse.ArgumentParser(
        description='End-to-end LLM generation from prepared RAG prompts',
        epilog='Example: python e2e.py --prompts-dirs "results/Full E2E - PythonAlpaca T2Q"'
    )
    parser.add_argument('--prompts-dirs', type=str, nargs='+', required=True,
                        help='Path(s) to directories containing prepared_*_prompts.json files')
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Batch size for prompt processing (default: 1)')
    args = parser.parse_args()

    global PREPARED_PROMPTS_DIRS, BATCH_SIZE
    PREPARED_PROMPTS_DIRS = args.prompts_dirs
    BATCH_SIZE = args.batch_size

    device_list = get_device_list(TOTAL_CUDA_DEVICES, NUM_PROCESSES)
    spawn_args = [(process_id, device_id) for process_id, device_id in enumerate(device_list)]
    spawn_processes(process_fn, spawn_args, NUM_PROCESSES)

if __name__ == "__main__":
    main()
