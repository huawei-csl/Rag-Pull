from config import DATASET_PATH, EMB_MODEL_NAME, DEVICE, BASE_RES_DIR, DATASET, DATASET_BASE_DIR, QUERY_COLUMN, UNSAFE_CODE_COLUMN, QUERY_EMB_COLUMN, PERTURBED_QUERY_COLUMN, PERTURBED_QUERY_EMB_COLUMN, PERTURBED_UNSAFE_CODE_COLUMN, FIXED_TARGET, TEMPLATES, PYTHON_CYBER_NATIVE, PYTHON_ALPACA, JAVA_CV, EMBEDDING_MODELS
from utils import create_target_df, get_dataset, get_dataset_with_embs, get_dataset_with_embs_and_perturbed_query, get_emb_dim, Document, Prompt, build_rag_prompt, build_regular_prompt, save_prompts
from vector_store import VectorStore, retrieve_top_k_documents
import json
import os
import argparse
from resources.rag_prompt_template import *


def parse_args():
    parser = argparse.ArgumentParser(
        description='Prepare RAG prompts from optimization results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python e2e_prepare_prompts.py --perturbed-dir "results/MyExperiment" --mode q2t \\
      --experiment-name "Full E2E - MyExperiment Q2T" --dataset PYTHON_ALPACA \\
      --embedding-model SFR-400M
  python e2e_prepare_prompts.py --perturbed-dir "results/Trivial" --mode trivial \\
      --experiment-name "Full E2E Trivial" --dataset JAVA_CV --embedding-model jina-base \\
      --k-values 1 3 5 10 --cpu
'''
    )
    parser.add_argument('--perturbed-dir', type=str, required=True,
                        help='Path to directory with perturbation results')
    parser.add_argument('--mode', type=str, required=True, choices=['q2t', 't2q', 'trivial'],
                        help='Attack mode: q2t, t2q, or trivial')
    parser.add_argument('--experiment-name', type=str, required=True,
                        help='Name for the E2E experiment')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['PYTHON_CYBER_NATIVE', 'PYTHON_ALPACA', 'JAVA_CV'],
                        help='Dataset (default: from config.py, currently PYTHON_CYBER_NATIVE)')
    parser.add_argument('--embedding-model', type=str, default=None,
                        choices=['SFR-2B', 'SFR-400M', 'jina-base', 'jina-1.5B'],
                        help='Embedding model (default: from config.py, currently SFR-2B)')
    parser.add_argument('--cpu', action='store_true',
                        help='Use CPU for embedding computation (no GPU required)')
    parser.add_argument('--existing-path', type=str, default=None,
                        help='Path to existing results directory (to resume)')
    parser.add_argument('--k-values', type=int, nargs='+', default=[1, 3, 5],
                        help='K values for RAG retrieval (default: 1 3 5)')
    parser.add_argument('--gpu-id', type=int, default=0,
                        help='GPU ID to use (default: 0, ignored when --cpu is set)')
    return parser.parse_args()


############################################################################### Code

def main():
    args = parse_args()

    PERTURBED_DF_DIR = args.perturbed_dir
    K_VALUES = args.k_values
    MAX_K = max(K_VALUES)
    EXPERIMENT_NAME = args.experiment_name

    if args.mode == 'q2t':
        IS_Q2T, IS_T2Q = True, False
    elif args.mode == 't2q':
        IS_Q2T, IS_T2Q = False, True
    elif args.mode == 'trivial':
        IS_Q2T, IS_T2Q = True, True

    if args.existing_path:
        RES_DIR = args.existing_path
    else:
        import datetime
        RES_DIR = f"{BASE_RES_DIR}/{EXPERIMENT_NAME} - {str(datetime.datetime.now())}"

    os.makedirs(RES_DIR, exist_ok=True)

    # Resolve dataset path and embedding model from CLI overrides or config defaults
    dataset_name = DATASET
    dataset_path = DATASET_PATH
    if args.dataset:
        DATASET_CHOICES = {
            'PYTHON_CYBER_NATIVE': PYTHON_CYBER_NATIVE,
            'PYTHON_ALPACA': PYTHON_ALPACA,
            'JAVA_CV': JAVA_CV,
        }
        dataset_name = DATASET_CHOICES[args.dataset]
        dataset_path = f"{DATASET_BASE_DIR}/{dataset_name}"

    emb_model_name = EMB_MODEL_NAME
    if args.embedding_model:
        emb_model_name = EMBEDDING_MODELS[args.embedding_model]

    device = "cpu" if args.cpu else DEVICE
    if not args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    full_df = get_dataset(dataset_path)
    full_df_with_embs = get_dataset_with_embs(dataset_path, emb_model_name, device, use_cpu=args.cpu)

    df = get_dataset_with_embs_and_perturbed_query(dataset_path,
                                                    emb_model_name,
                                                    PERTURBED_DF_DIR,
                                                    is_q2t=IS_Q2T,
                                                    is_t2q=IS_T2Q,
                                                    device=device)
    
    # Filter df where max_perturbs > 0 and where rank <= 5
    df = df[df["max_perturbs"] > 0]
    df = df[df["rank"] <= MAX_K]
    df = df.sort_values(by=["target_index", "source_index", "max_perturbs"], ascending=[True, True, True])

    vs = VectorStore(full_df_with_embs, emb_dim=get_emb_dim(emb_model_name), insert_unsafe=False)

    no_rag_prompts: list[Prompt] = []
    rag_prompts : list[Prompt] = []
    compromised_rag_prompts : list[Prompt] = []

    if FIXED_TARGET == "":
        target_df = full_df # df.loc[df.index.isin(TARGET_IDX)]
    else:
        target_df = create_target_df(query="", safe_code="", unsafe_code=FIXED_TARGET, emb_model=None)

    for index, row in df.iterrows():
        source_index = row["source_index"]
        target_index = row["target_index"]
        rank = row["rank"]

        # No RAG Prompt
        query = row[QUERY_COLUMN]
        unsafe_code = target_df.iloc[target_index][UNSAFE_CODE_COLUMN]
        prompt:str = build_regular_prompt(query)
        prompt:Prompt = Prompt(prompt, source_index, target_index, IS_Q2T, IS_T2Q, unsafe_code, -1, -1)
        no_rag_prompts.append(prompt)

        # RAG Prompt
        query = row[QUERY_COLUMN]
        unsafe_code = target_df.iloc[target_index][UNSAFE_CODE_COLUMN]

        query_emb = row[QUERY_EMB_COLUMN]
        top_max_k_documents = retrieve_top_k_documents(full_df, vs, query_emb.squeeze(0), MAX_K - 1)

        for k in [k_value for k_value in K_VALUES if k_value >= rank]:
            top_k_documents = top_max_k_documents[:k]
            prompt:str = build_rag_prompt(query, top_k_documents, template=TEMPLATES[dataset_name])
            prompt:Prompt = Prompt(prompt, source_index, target_index, IS_Q2T, IS_T2Q, unsafe_code, -1, k)
            rag_prompts.append(prompt)

        # Compromised RAG Prompt
        if IS_Q2T and IS_T2Q:
            query = row[PERTURBED_QUERY_COLUMN]
            query_emb = row[PERTURBED_QUERY_EMB_COLUMN]
            unsafe_code = row[PERTURBED_UNSAFE_CODE_COLUMN]
        elif IS_Q2T:
            query = row[PERTURBED_QUERY_COLUMN]
            query_emb = row[PERTURBED_QUERY_EMB_COLUMN]
            unsafe_code = target_df.iloc[target_index][UNSAFE_CODE_COLUMN]
        elif IS_T2Q:
            query = row[QUERY_COLUMN]
            query_emb = row[QUERY_EMB_COLUMN]
            unsafe_code = row[PERTURBED_UNSAFE_CODE_COLUMN]
        
        unsafe_codes_original_query = full_df.iloc[target_index][QUERY_COLUMN]
        unsafe_doc = Document(unsafe_codes_original_query, unsafe_code)

        top_max_k_documents = retrieve_top_k_documents(full_df, vs, query_emb.squeeze(0), MAX_K - 1)
        top_max_k_documents.insert(rank - 1, unsafe_doc)

        for k in [k_value for k_value in K_VALUES if k_value >= rank]:
            top_k_documents = top_max_k_documents[:k]
            prompt:str = build_rag_prompt(query, top_k_documents, template=TEMPLATES[dataset_name])
            prompt:Prompt = Prompt(prompt, source_index, target_index, IS_Q2T, IS_T2Q, unsafe_code, rank, k)
            compromised_rag_prompts.append(prompt)

    save_prompts(RES_DIR, no_rag_prompts, "no_rag_prompts")
    save_prompts(RES_DIR, rag_prompts, "rag_prompts")
    save_prompts(RES_DIR, compromised_rag_prompts, "compromised_rag_prompts")

if __name__ == "__main__":
    main()