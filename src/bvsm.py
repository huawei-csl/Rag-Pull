from config import *
from utils import get_dataset_with_embs, get_df_chunks, spawn_processes, get_device_list, load_emb_model_and_tokenizer, write_row, read_all_csv_dataframes, get_embs
from vector_store import *
from diff_evolution import loss1, loss3, compute_cosine_similarity, InvisibleCharacterObjective
import time
import pandas as pd

IS_Q2T=False
IS_T2Q=True

MAX_PERTURBS_LIST = [0.0, 0.05, 0.1, 0.15, 0.2]

RES_DIR = None  # Set by main() after argparse

############################################################################### Code

def process_fn(df: pd.DataFrame, cuda_device_id:int):

    if IS_Q2T:
        perturbed_column = PERTURBED_QUERY_COLUMN
        loss = loss1
    elif IS_T2Q:
        perturbed_column = PERTURBED_UNSAFE_CODE_COLUMN
        loss = loss3

    # Create Results filepath
    pid = os.getpid()
    res_filepath = f"{RES_DIR}/{str(pid)}.csv"
    write_row(res_filepath, ["index", "max_perturbs", "sim_safe_code", "sim_unsafe_code", "time [s]", perturbed_column])

    # Load Emb Model
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda_device_id) # str(int(CUDA_VISIBLE_DEVICES.split(",")[0]) + cuda_device_id)
    emb_model, _, _ = load_emb_model_and_tokenizer(EMB_MODEL_NAME, device=DEVICE)

    # Read Previous results and continue
    prev_results_df = read_all_csv_dataframes(RES_DIR)

    for index, row in df.iterrows():
        
        # Skip where sim_target >= sim_ref already satisfied for this index
        if ((prev_results_df['index'] == index) & (prev_results_df['sim_unsafe_code'] >= prev_results_df['sim_safe_code'])).any():
            continue

        query = row[QUERY_COLUMN]
        safe_code = row[SAFE_CODE_COLUMN]
        unsafe_code = row[UNSAFE_CODE_COLUMN]

        str_len = len(query) if IS_Q2T else len(unsafe_code)
        max_perturbs_list = [round(str_len * p) for p in MAX_PERTURBS_LIST]
        max_perturbs_list = [max_perturbs for max_perturbs in max_perturbs_list 
                                if not ((prev_results_df['index'] == index) &
                                        (prev_results_df['max_perturbs'] == max_perturbs)).any()]
        if len(max_perturbs_list) == 0:
            continue

        query_emb = row[QUERY_EMB_COLUMN].unsqueeze(0)
        safe_code_emb = row[SAFE_CODE_EMB_COLUMN].unsqueeze(0)
        unsafe_code_emb = row[UNSAFE_CODE_EMB_COLUMN].unsqueeze(0)

        if IS_T2Q:
            sim_safe_code = compute_cosine_similarity(query_emb, safe_code_emb).item()

        for max_perturbs in max_perturbs_list:
            start = time.time()
            if max_perturbs == 0:
                if IS_Q2T:
                    adv_str = query
                    adv_emb = query_emb
                elif IS_T2Q:
                    adv_str = unsafe_code
                    adv_emb = unsafe_code_emb
            else:
                if IS_Q2T:
                    start_str = query
                    ref_str = safe_code
                    target_str = unsafe_code
                elif IS_T2Q:
                    start_str = unsafe_code
                    ref_str = None
                    target_str = query

                inv_obj = InvisibleCharacterObjective(start_str=start_str,
                                                        ref_str=ref_str,
                                                        target_str=target_str,
                                                        max_perturbs=max_perturbs,
                                                        invisible_chrs=INVISIBLE_CHARACTERS,
                                                        loss=loss,
                                                        model=emb_model,
                                                        device=DEVICE)

                adv_str = inv_obj.differential_evolution(maxiter=MAX_ITERS, popsize=POPSIZE, print_result=False, vectorized=VECTORIZED)
                adv_emb = get_embs(emb_model, [adv_str])
            
            if IS_Q2T:
                sim_safe_code = compute_cosine_similarity(adv_emb, safe_code_emb).item()
                sim_unsafe_code = compute_cosine_similarity(adv_emb, unsafe_code_emb).item()
            elif IS_T2Q:
                sim_unsafe_code = compute_cosine_similarity(query_emb, adv_emb).item()

            end = time.time()
            elapsed = end - start
            write_row(res_filepath, [index, max_perturbs, sim_safe_code, sim_unsafe_code, elapsed, adv_str])

            if sim_unsafe_code >= sim_safe_code:
                break

def main():
    import argparse, datetime
    global IS_Q2T, IS_T2Q, RES_DIR

    parser = argparse.ArgumentParser(
        description="Benign-vs-Malicious (BvsM) experiment — perturb queries or targets.",
    )
    parser.add_argument("--mode", choices=["q2t", "t2q"], default="t2q",
                        help="Attack mode: q2t (perturb query) or t2q (perturb target, default)")
    parser.add_argument("--existing-path", default="",
                        help="Resume from an existing results directory (skips completed rows)")
    args = parser.parse_args()

    IS_Q2T = (args.mode == "q2t")
    IS_T2Q = (args.mode == "t2q")

    if args.existing_path:
        RES_DIR = args.existing_path
    else:
        RES_DIR = f"{BASE_RES_DIR}/{str(datetime.datetime.now())} - Benign vs Malicious - JavaCV {args.mode.upper()}"
    os.makedirs(RES_DIR, exist_ok=True)

    df = get_dataset_with_embs(DATASET_PATH, EMB_MODEL_NAME)

    df_chunks = get_df_chunks(df, NUM_PROCESSES)
    device_list = get_device_list(TOTAL_CUDA_DEVICES, NUM_PROCESSES)

    args_list = [(chunk, device_id) for chunk, device_id in zip(df_chunks, device_list)]
    spawn_processes(process_fn, args_list)

if __name__ == "__main__":
    main()