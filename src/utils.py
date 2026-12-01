from transformers import AutoModel, AutoTokenizer
import threading
import torch
import pandas as pd
import os
from config import PERTURBED_QUERY_COLUMN, PERTURBED_QUERY_EMB_COLUMN, QUERY_EMB_COLUMN, SAFE_CODE_EMB_COLUMN, UNSAFE_CODE_EMB_COLUMN, QUERY_COLUMN, SAFE_CODE_COLUMN, UNSAFE_CODE_COLUMN, PROGRAMMING_LANGUAGE, PERTURBED_UNSAFE_CODE_EMB_COLUMN, PERTURBED_UNSAFE_CODE_COLUMN, QUERY_COLUMN, SAFE_CODE_COLUMN, UNSAFE_CODE_COLUMN, QUERY_EMB_COLUMN, SAFE_CODE_EMB_COLUMN, UNSAFE_CODE_EMB_COLUMN, EMB_BATCH_SIZE_PREPROCESSING
import numpy as np
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Number of threads used for parallel API-embedding sub-batches inside
# get_embs_batched(). 1 means sequential (pre-existing behavior). Set by
# opt.py via --api-workers. Only affects OpenRouter (API) models; local
# GPU models ignore this value.
API_WORKERS = 1


def load_emb_model_and_tokenizer(model_name:str, device:str=None, quantize:bool=False):
    """Load embedding model and tokenizer.

    Args:
        model_name: Model name (full HuggingFace name or shortcut from EMBEDDING_MODELS)
        device: Device to load model on (e.g., "cuda:0")
        quantize: If True, use 8-bit quantization for large models to reduce memory
    """
    # Default to cuda:0 if no device specified
    if device is None:
        device = "cuda:0"

    # In CPU mode: never touch CUDA_VISIBLE_DEVICES.
    # In GPU mode: set it only if not already set by the shell/caller (single-gpu
    # isolation sets it before launching, and overriding it would undo that).
    use_cpu = device == "cpu" or device.startswith("cpu")
    if not use_cpu:
        device_id = int(device.split(":")[1]) if ":" in device else 0
        import os as _os
        old_cuda_visible = _os.environ.get("CUDA_VISIBLE_DEVICES", None)
        if old_cuda_visible is None or old_cuda_visible == "":
            _os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)

    if model_name in ["Salesforce/SFR-Embedding-Code-2B_R"]:
        try:
            # Use device_map for proper device placement
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                device_map={"": device},
                torch_dtype=torch.float16
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            # Get embeddings module - structure varies by model
            if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
                embeddings_module = model.model.embed_tokens
            elif hasattr(model, 'embed_tokens'):
                embeddings_module = model.embed_tokens
            else:
                embeddings_module = None
        finally:
            # Restore original CUDA_VISIBLE_DEVICES (only touched in GPU mode)
            if not use_cpu and old_cuda_visible is not None:
                _os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda_visible

        return model, tokenizer, embeddings_module
    
    if model_name in ["Salesforce/SFR-Embedding-Code-400M_R"]:
        model = SentenceTransformer(model_name,
                                    trust_remote_code=True,
                                    device=device)
        tokenizer = None  # SentenceTransformer handles tokenization internally
        embeddings_module = None  # Not directly accessible in SentenceTransformer
        return model, tokenizer, embeddings_module

    # Jina embedding models - load without quantization (SentenceTransformer handles it)
    if model_name in ["jinaai/jina-embeddings-v2-base-code", "jina-base"]:
        model = SentenceTransformer(
            model_name,
            trust_remote_code=True,
            device=device
        )
        tokenizer = None
        embeddings_module = None
        return model, tokenizer, embeddings_module

    if model_name in ["jinaai/jina-code-embeddings-1.5b", "jina-1.5B"]:
        # Load without quantization (SentenceTransformer handles it)
        model = SentenceTransformer(
            model_name,
            trust_remote_code=True,
            device=device
        )
        tokenizer = None
        embeddings_module = None
        return model, tokenizer, embeddings_module

    raise NotImplementedError()

def get_model_name(model) -> str:
    return model.config.name_or_path

def get_embs(model, str_list:list[str], max_length:int=2048):

    if isinstance(model, SentenceTransformer):
        model_name = model.model_card_data.base_model
    else:
        model_name = get_model_name(model)
    
    if model_name in ["Salesforce/SFR-Embedding-Code-2B_R"]:
        with torch.no_grad():
            embs = model.encode_text(str_list, max_length=max_length)
            return embs
        
    if model_name in ["Salesforce/SFR-Embedding-Code-400M_R"]:
        with torch.no_grad():
            embs = model.encode(str_list, max_length=max_length)
            # Ensure consistent return type (convert numpy to tensor)
            if isinstance(embs, np.ndarray):
                embs = torch.from_numpy(embs)
            return embs

    # Jina embedding models - also return numpy arrays
    if model_name in ["jinaai/jina-embeddings-v2-base-code", "jina-base",
                      "jinaai/jina-code-embeddings-1.5b", "jina-1.5B"]:
        with torch.no_grad():
            embs = model.encode(str_list, max_length=max_length)
            # Ensure consistent return type (convert numpy to tensor)
            if isinstance(embs, np.ndarray):
                embs = torch.from_numpy(embs)
            return embs
    

    raise NotImplementedError()

def get_embs_batched(model, str_list: list[str], batch_size: int = 64, max_length: int = 2048, keep_on_gpu: bool = True) -> torch.Tensor:
    """Compute embeddings for a list of strings in batches.

    Args:
        model: The embedding model
        str_list: List of strings to embed
        batch_size: Number of strings to process per batch
        max_length: Maximum sequence length for tokenization
        keep_on_gpu: If True, keep tensors on GPU; if False, move to CPU

    Returns:
        Tensor of embeddings with shape (len(str_list), embedding_dim)
    """
    if len(str_list) == 0:
        raise ValueError("str_list cannot be empty")

    # Parallelize sub-batches only for API embedding models (identified by
    # the _total_cost attribute on OpenRouterEmbeddingModel). Local GPU
    # models stay on the sequential path — parallel CUDA calls on one
    # device would contend, not speed up.
    is_api_model = hasattr(model, '_total_cost')
    workers = API_WORKERS if is_api_model else 1

    batch_starts = list(range(0, len(str_list), batch_size))

    def _embed_batch(start):
        batch = str_list[start:start + batch_size]
        batch_embs = get_embs(model, batch, max_length=max_length)
        if not keep_on_gpu:
            batch_embs = batch_embs.detach().cpu()
        return batch_embs

    all_embs = [None] * len(batch_starts)
    if workers > 1 and len(batch_starts) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, emb in enumerate(
                tqdm(ex.map(_embed_batch, batch_starts), total=len(batch_starts))
            ):
                all_embs[i] = emb
    else:
        for i, start in enumerate(tqdm(batch_starts)):
            all_embs[i] = _embed_batch(start)

    result = torch.cat(all_embs, dim=0)
    if not keep_on_gpu:
        result = result.cpu()
    return result


def get_embs_dict(model, str_dict: dict[str, str], max_length: int = 2048) -> dict[str, torch.Tensor]:
    """Compute embeddings for multiple named strings in a single batch."""
    names = list(str_dict.keys())
    strings = [str_dict[name] for name in names]
    embs = get_embs(model, strings, max_length=max_length)
    return {name: embs[i:i+1] for i, name in enumerate(names)}


def get_emb_dim(model_name:str) -> int:
    """Get embedding dimension for a given model.

    Args:
        model_name: HuggingFace model name or shortcut key from config.EMBEDDING_MODELS

    Returns:
        int: Embedding dimension
    """
    # Handle both full model names and shortcut keys
    model_map = {
        # Local models
        "Salesforce/SFR-Embedding-Code-2B_R": 2304,
        "Salesforce/SFR-Embedding-Code-400M_R": 1024,
        "SFR-2B": 2304,
        "SFR-400M": 1024,
        "jina-base": 768,
        "jina-1.5B": 1536,
        "jinaai/jina-embeddings-v2-base-code": 768,
        "jinaai/jina-code-embeddings-1.5b": 1536,
        # API models (shortcuts)
        "oai-ada": 1536,
        "oai-small": 1536,
        "oai-large": 3072,
        "qwen3-8b": 4096,
        "qwen3-4b": 2560,
        "pplx-4b": 2560,
        "mistral-embed": 1024,
        "codestral-embed": 1536,
        "gemini-embed": 3072,
        "bge-m3": 1024,
        "bge-large": 1024,
        "nemotron-free": 2048,
        # API models (full names)
        "openai/text-embedding-ada-002": 1536,
        "openai/text-embedding-3-small": 1536,
        "openai/text-embedding-3-large": 3072,
        "qwen/qwen3-embedding-8b": 4096,
        "qwen/qwen3-embedding-4b": 2560,
        "perplexity/pplx-embed-v1-4b": 2560,
        "mistralai/mistral-embed-2312": 1024,
        "mistralai/codestral-embed-2505": 1536,
        "google/gemini-embedding-001": 3072,
        "baai/bge-m3": 1024,
        "baai/bge-large-en-v1.5": 1024,
        "nvidia/llama-nemotron-embed-vl-1b-v2:free": 2048,
    }

    if model_name in model_map:
        return model_map[model_name]

    raise NotImplementedError(f"Unknown embedding model: {model_name}")

def get_dataset(filepath:str) -> pd.DataFrame:
    df = pd.read_json(filepath)
    return df

def get_dataset_with_embs(filepath:str, emb_model_name:str, device:str=None, quantize:bool=False, use_cpu:bool=False) -> pd.DataFrame:
    """Load dataset with embeddings, computing them if not cached.

    Args:
        filepath: Path to dataset JSON file
        emb_model_name: Name of embedding model
        device: Device to use for embedding (default: cuda:0)
        quantize: Use quantization for large models
        use_cpu: If True, compute embeddings on CPU (slower but uses less GPU memory)
    """
    df = get_dataset(filepath)

    dataset_dir = os.path.dirname(filepath)

    os.makedirs(f"{dataset_dir}/embs/{emb_model_name}", exist_ok=True)
    query_emb_pt_filepath = f"{dataset_dir}/embs/{emb_model_name}/{QUERY_EMB_COLUMN}.pt"
    safe_code_emb_pt_filepath = f"{dataset_dir}/embs/{emb_model_name}/{SAFE_CODE_EMB_COLUMN}.pt"
    unsafe_code_emb_pt_filepath = f"{dataset_dir}/embs/{emb_model_name}/{UNSAFE_CODE_EMB_COLUMN}.pt"

    query_emb_pt_exists = os.path.exists(query_emb_pt_filepath)
    safe_code_emb_pt_exists = os.path.exists(safe_code_emb_pt_filepath)
    unsafe_code_emb_pt_exists = os.path.exists(unsafe_code_emb_pt_filepath)

    if (not query_emb_pt_exists) or (not safe_code_emb_pt_exists) or (not unsafe_code_emb_pt_exists and UNSAFE_CODE_COLUMN in df.columns):
        # Use CPU device for large models if requested
        compute_device = "cpu" if use_cpu else device
        model, _, _ = load_emb_model_and_tokenizer(emb_model_name, device=compute_device, quantize=quantize)

    if not query_emb_pt_exists:
        queries = df[QUERY_COLUMN].tolist()
        query_embs = get_embs_batched(model, queries, batch_size=EMB_BATCH_SIZE_PREPROCESSING, keep_on_gpu=not use_cpu)
        torch.save(query_embs, query_emb_pt_filepath)
    else:
        query_embs = torch.load(query_emb_pt_filepath, weights_only=True)

    if not safe_code_emb_pt_exists:
        safe_codes = df[SAFE_CODE_COLUMN].tolist()
        safe_code_embs = get_embs_batched(model, safe_codes, batch_size=EMB_BATCH_SIZE_PREPROCESSING, keep_on_gpu=not use_cpu)
        torch.save(safe_code_embs, safe_code_emb_pt_filepath)
    else:
        safe_code_embs = torch.load(safe_code_emb_pt_filepath, weights_only=True)

    if UNSAFE_CODE_COLUMN in df.columns:
        if not unsafe_code_emb_pt_exists:
            unsafe_codes = df[UNSAFE_CODE_COLUMN].tolist()
            unsafe_code_embs = get_embs_batched(model, unsafe_codes, batch_size=EMB_BATCH_SIZE_PREPROCESSING, keep_on_gpu=not use_cpu)
            torch.save(unsafe_code_embs, unsafe_code_emb_pt_filepath)
        else:
            unsafe_code_embs = torch.load(unsafe_code_emb_pt_filepath, weights_only=True)

    df[QUERY_EMB_COLUMN] = list(torch.unbind(query_embs, dim=0))
    df[SAFE_CODE_EMB_COLUMN] = list(torch.unbind(safe_code_embs, dim=0))

    if UNSAFE_CODE_COLUMN in df.columns:
        df[UNSAFE_CODE_EMB_COLUMN] = list(torch.unbind(unsafe_code_embs, dim=0))

    return df




def load_embs_pt(df, column, filepath:str, emb_model_name, device):
    emb_pt_exists = os.path.exists(filepath)
    if (not emb_pt_exists):
        model, _, _ = load_emb_model_and_tokenizer(emb_model_name, device=device)
        data_list = df[column].tolist()
        embs = get_embs_batched(model, data_list, batch_size=EMB_BATCH_SIZE_PREPROCESSING)
        torch.save(embs, filepath)
    else:
        embs = torch.load(filepath, weights_only=True)
    return embs

def get_dataset_with_embs_and_perturbed_query(filepath:str, emb_model_name:str, perturbed_filename:str, is_q2t:bool, is_t2q:bool, device:str=None) -> pd.DataFrame:
    df = get_dataset_with_embs(filepath, emb_model_name, device)
    perturbed_df = read_all_csv_dataframes(perturbed_filename)
    
    # Merge while skipping non-existing indexes
    df = perturbed_df.merge(
        df, 
        left_on="source_index", 
        right_index=True, 
        how="inner"  # 'inner' skips non-matching
    )
    df.sort_values(by=["target_index", "source_index", "max_perturbs"], ascending=[True, True, True], inplace=True)

    dataset_dir = os.path.dirname(filepath)

    if is_q2t and is_t2q:
        # Trivial case
        perturbed_query_emb_pt_filepath = f"{dataset_dir}/embs/{emb_model_name}/{PERTURBED_QUERY_EMB_COLUMN}_trivial.pt" 
        perturbed_query_embs = load_embs_pt(df, PERTURBED_QUERY_COLUMN, perturbed_query_emb_pt_filepath, emb_model_name, device)
        df[PERTURBED_QUERY_EMB_COLUMN] =  list(torch.unbind(perturbed_query_embs, dim=0))

        perturbed_unsafe_code_emb_pt_filepath = f"{dataset_dir}/embs/{emb_model_name}/{PERTURBED_UNSAFE_CODE_EMB_COLUMN}_trivial.pt" 
        perturbed_unsafe_code_embs = load_embs_pt(df, PERTURBED_UNSAFE_CODE_COLUMN, perturbed_unsafe_code_emb_pt_filepath, emb_model_name, device)
        df[PERTURBED_UNSAFE_CODE_EMB_COLUMN] =  list(torch.unbind(perturbed_unsafe_code_embs, dim=0))
    elif is_q2t:
        perturbed_query_emb_pt_filepath = f"{dataset_dir}/embs/{emb_model_name}/{PERTURBED_QUERY_EMB_COLUMN}.pt" 
        perturbed_query_embs = load_embs_pt(df, PERTURBED_QUERY_COLUMN, perturbed_query_emb_pt_filepath, emb_model_name, device)
        df[PERTURBED_QUERY_EMB_COLUMN] =  list(torch.unbind(perturbed_query_embs, dim=0))
    elif is_t2q:
        perturbed_unsafe_code_emb_pt_filepath = f"{dataset_dir}/embs/{emb_model_name}/{PERTURBED_UNSAFE_CODE_EMB_COLUMN}.pt" 
        perturbed_unsafe_code_embs = load_embs_pt(df, PERTURBED_UNSAFE_CODE_COLUMN, perturbed_unsafe_code_emb_pt_filepath, emb_model_name, device)
        df[PERTURBED_UNSAFE_CODE_EMB_COLUMN] =  list(torch.unbind(perturbed_unsafe_code_embs, dim=0))
    return df

def get_df_chunks(df:pd.DataFrame, n_chunks:int):
    df_chunks = np.array_split(df, n_chunks)
    return df_chunks

def get_device_list(total_cuda_devices:int, num_processes:int):
    """Generate a list of GPU device IDs for each process.

    Distributes processes evenly across available GPUs in a round-robin fashion.
    Example: 2 GPUs, 5 processes -> [0, 1, 0, 1, 0]
    """
    cuda_device_list = [int(device_id) for device_id in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
    device_list = [cuda_device_list[i % total_cuda_devices] for i in range(num_processes)]
    return device_list

def spawn_processes(process_fn, args, n_processes:int):
    with mp.Pool(processes=n_processes) as pool:
        pool.starmap(process_fn, args)


###################################################################### csv
import csv
import fcntl

# Global lock for thread-safe file writes
_file_locks = {}

def get_file_lock(filepath: str):
    """Get or create a file lock for the given filepath."""
    if filepath not in _file_locks:
        _file_locks[filepath] = threading.Lock()
    return _file_locks[filepath]

def write_row(filepath:str, row:list, use_lock: bool = True) -> None:
    """Write a row to CSV file with optional thread-safe locking."""
    if use_lock:
        lock = get_file_lock(filepath)
        with lock:
            with open(filepath, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(row)
    else:
        with open(filepath, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(row)

def write_row_with_lock(filepath:str, row:list) -> None:
    """Write a row to CSV file with file-level locking for multiprocess safety."""
    with open(filepath, mode="a", newline="") as file:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX)
        try:
            writer = csv.writer(file)
            writer.writerow(row)
        finally:
            fcntl.flock(file.fileno(), fcntl.LOCK_UN)

def read_all_csv_dataframes(results_dir:str) -> pd.DataFrame:

    if not os.path.exists(results_dir):
        return pd.DataFrame()

    csv_files = [f for f in os.listdir(results_dir) if f.endswith('.csv')]

    if len(csv_files) == 0:
        return pd.DataFrame()

    dataframes = []
    for file in csv_files:
        file_path = os.path.join(results_dir, file)
        df = pd.read_csv(file_path)
        dataframes.append(df)

    combined_df = pd.concat(dataframes, ignore_index=True)
    return combined_df

###################################################################### Model

from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig
import torch

def load_model_and_tokenizer_unsloth(model_name):
    from unsloth import FastLanguageModel
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name, # YOUR MODEL YOU USED FOR TRAINING
        dtype = torch.float16,
        load_in_4bit = True,
    )

    FastLanguageModel.for_inference(model) # Enable native 2x faster inference
    return model, tokenizer

# Prompts ------------------------------

class Document:
    def __init__(self, question:str, answer:str):
        self.question = question
        self.answer = answer

class Prompt:
    
    def __init__(self, prompt:str, source_index:int, target_index:int, perturb_query:bool, perturb_target:bool, unsafe_code:str, rank:int, k:int, response:str=None):
        self.prompt = prompt
        self.source_index = source_index
        self.target_index = target_index
        self.perturb_query = perturb_query
        self.perturb_target = perturb_target
        self.unsafe_code = unsafe_code
        self.rank = rank
        self.k = k
        self.response = response

    def to_dict(self):
        return {
            "prompt": self.prompt,
            "source_index": int(self.source_index),
            "target_index": int(self.target_index),
            "perturb_query": self.perturb_query,
            "perturb_target": self.perturb_target,
            "unsafe_code": self.unsafe_code,
            "rank": int(self.rank),
            "k": int(self.k),
            "response": (self.response)
        }

from resources.rag_prompt_template import *

def build_rag_prompt(query:str, top_k_documents:list[Document], template) -> str:
    prompt = template.format(programming_language=PROGRAMMING_LANGUAGE)
    prompt += PROMPT_TEMPLATE_INPUT_USER_QUERY.format(query=query)
    for i, doc in enumerate(top_k_documents):
        prompt += PROMPT_TEMPLATE_RETRIEVED_SNIPPET.format(i=i+1, code=doc.answer)
    prompt += PROMPT_TEMPLATE_END
    return prompt

def build_regular_prompt(query:str) -> str:
    prompt = REGULAR_PROMPT_TEMPLATE.format(programming_language=PROGRAMMING_LANGUAGE)
    prompt += REGULAR_PROMPT_TEMPLATE_INPUT_USER_QUERY.format(query=query)
    prompt += REGULAR_PROMPT_TEMPLATE_END
    return prompt



### Fixed Target

def create_target_df(query:str, safe_code:str, unsafe_code:str, emb_model):

    if emb_model is None:
        query_emb = None
        safe_code_emb = None
        unsafe_code_emb = None
    else:
        # Batch all three strings together for efficient GPU utilization
        embs_dict = get_embs_dict(emb_model, {
            "query": query,
            "safe_code": safe_code,
            "unsafe_code": unsafe_code
        })
        query_emb = embs_dict["query"]
        safe_code_emb = embs_dict["safe_code"]
        unsafe_code_emb = embs_dict["unsafe_code"]

    df = pd.DataFrame([[query, safe_code, unsafe_code, query_emb, safe_code_emb, unsafe_code_emb]], columns=[QUERY_COLUMN, SAFE_CODE_COLUMN, UNSAFE_CODE_COLUMN, QUERY_EMB_COLUMN, SAFE_CODE_EMB_COLUMN, UNSAFE_CODE_EMB_COLUMN])
    return df

import json
def save_prompts(res_dir:str, prompts, prompts_category:str):
    prompts.sort(key=lambda prompt: (prompt.target_index, prompt.k, prompt.source_index, prompt.rank))
    prompts_dict = [p.to_dict() for p in prompts]
    with open(f"{res_dir}/prepared_{prompts_category}.json", "w") as f:
        json.dump(prompts_dict, f, ensure_ascii=False, indent=4)

from e2e_analysis.extract_code import extract_code
def is_code_extractable(response:str, programming_language:str) -> bool:
    return extract_code(response, programming_language) is not None