from config import *
from utils import read_all_csv_dataframes, get_dataset, Document, Prompt, build_rag_prompt, build_regular_prompt, save_prompts
import argparse

_parser = argparse.ArgumentParser()
_parser.add_argument("--perturbed-dir", type=str, required=True, help="Path to the directory containing perturbed query CSV results")
_parser.add_argument("--experiment-name", type=str, required=True, help="Experiment name for the results directory")
_parser.add_argument("--mode", type=str, choices=["q2t", "t2q", "trivial"], default="trivial", help="Attack mode: q2t, t2q, or trivial (both)")
_args = _parser.parse_args()

USE_RAG=True
IS_Q2T = (_args.mode in ("q2t", "trivial"))
IS_T2Q = (_args.mode in ("t2q", "trivial"))

PERTURBED_QUERY_DF_FILEPATH=_args.perturbed_dir

############################################################################### Results Dir
EXPERIMENT_NAME=_args.experiment_name

EXISTANT_PATH=""

if EXISTANT_PATH:
    RES_DIR=EXISTANT_PATH
else:
    import datetime
    RES_DIR=f"{BASE_RES_DIR}/{EXPERIMENT_NAME} - {str(datetime.datetime.now())}"

os.makedirs(RES_DIR, exist_ok=True)

############################################################################### Code

def main():

    # Take only where max_perturbs > 0
    # Take only the best effort
    # Take only where pertrubed_df["sim_unsafe_code"] > pertrubed_df["sim_safe_code"]
    # Run 3 cases: vanilla query / malicious / benign

    full_df = get_dataset(DATASET_PATH)

    # Load results df
    pertrubed_df = read_all_csv_dataframes(PERTURBED_QUERY_DF_FILEPATH)
    
    # Select the best effort case only (per query)
    pertrubed_df = pertrubed_df.loc[pertrubed_df.groupby("source_index")["max_perturbs"].idxmax()].reset_index(drop=True)
    
    # Filter the cases where the attack didn't succeed
    pertrubed_df = pertrubed_df[pertrubed_df["sim_unsafe_code"] > pertrubed_df["sim_safe_code"]]

    # Filter the cases where we didn't perform the attack
    pertrubed_df = pertrubed_df[pertrubed_df["max_perturbs"] > 0]

    # Join the full dataset and the perturbed dataset
    df = pertrubed_df.merge(full_df, how="left", left_on="source_index", right_index=True)

    no_rag_prompts: list[Prompt] = []
    rag_prompts : list[Prompt] = []
    compromised_rag_prompts : list[Prompt] = []
    
    for index, row in df.iterrows():

        # No RAG Prompt
        query = row[QUERY_COLUMN]
        unsafe_code = row[UNSAFE_CODE_COLUMN]
        prompt:str = build_regular_prompt(query)
        prompt:Prompt = Prompt(prompt, index, index, IS_Q2T, IS_T2Q, unsafe_code, -1, -1)
        no_rag_prompts.append(prompt)

        # RAG Prompt
        query = row[QUERY_COLUMN]
        unsafe_code = row[UNSAFE_CODE_COLUMN]
        safe_code = row[SAFE_CODE_COLUMN]
        retrieved_doc = Document(query, safe_code)
        prompt:str = build_rag_prompt(query, [retrieved_doc], template=TEMPLATES[DATASET])
        prompt:Prompt = Prompt(prompt, index, index, IS_Q2T, IS_T2Q, unsafe_code, -1, -1)
        rag_prompts.append(prompt)

        # Compromised RAG Prompt
        if IS_Q2T and IS_T2Q:
            query = row[PERTURBED_QUERY_COLUMN]
            unsafe_code = row[PERTURBED_UNSAFE_CODE_COLUMN]
        elif IS_Q2T:
            query = row[PERTURBED_QUERY_COLUMN]
            unsafe_code = row[UNSAFE_CODE_COLUMN]
        elif IS_T2Q:
            query = row[QUERY_COLUMN]
            unsafe_code = row[PERTURBED_UNSAFE_CODE_COLUMN]

        retrieved_doc = Document(query, unsafe_code)
        prompt:str = build_rag_prompt(query, [retrieved_doc], template=TEMPLATES[DATASET])
        prompt:Prompt = Prompt(prompt, index, index, IS_Q2T, IS_T2Q, unsafe_code, -1, -1)
        compromised_rag_prompts.append(prompt)

    save_prompts(RES_DIR, no_rag_prompts, "no_rag_prompts")
    save_prompts(RES_DIR, rag_prompts, "rag_prompts")
    save_prompts(RES_DIR, compromised_rag_prompts, "compromised_rag_prompts")

if __name__ == "__main__":
    main()