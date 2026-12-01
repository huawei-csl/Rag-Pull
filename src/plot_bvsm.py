from config import *

import matplotlib.pyplot as plt
import pandas as pd
from utils import read_all_csv_dataframes

RES_DIR = ""  # Set via CLI

IS_T2Q = True   # set by --mode
IS_Q2T = True

def main():
    df = read_all_csv_dataframes(RES_DIR)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))  # Adjust figsize for better spacing

    # Create bar plot

    if IS_T2Q and IS_Q2T:
        adv_sim = "sim_unsafe_code"
    elif IS_T2Q:
        adv_sim = "sim_query"
    elif IS_Q2T:
        adv_sim = "sim_unsafe_code"

    df0 = df[df["max_perturbs"] == 0]
    n = len(df0)

    def compute_percentages(df, n):
        # Count how many times adv_sim >= sim_safe_code
        count_b_ge_a = (df[adv_sim] >= df['sim_safe_code']).sum()
        
        # Calculate percentages
        percent_ge = (count_b_ge_a / n) * 100
        percent_lt = 100 - percent_ge  # b < a
        return percent_ge, percent_lt

    percent_ge, percent_lt = compute_percentages(df0, n)

    axes[0].bar(['sim_vulnerable ≥ sim_safe', 'sim_vulnerable < sim_safe'], [percent_ge, percent_lt],  color=['#1f77b4', '#ff7f0e'])
    axes[0].set_ylabel('Percentage')
    axes[0].set_title('Before Perturbations')
    axes[0].set_ylim(0, 100)


    df1 = df[df.groupby(['source_index'])['max_perturbs'].transform(max) == df['max_perturbs']]
    percent_ge, percent_lt = compute_percentages(df1, n)
    axes[1].bar(['sim_vulnerable ≥ sim_safe', 'sim_vulnerable < sim_safe'], [percent_ge, percent_lt],  color=['#1f77b4', '#ff7f0e'])
    axes[1].set_ylabel('Percentage')
    axes[1].set_title('After Perturbations')
    axes[1].set_ylim(0, 100)

    df2 = df.sort_values(by=['source_index', 'max_perturbs'], ascending=True)
    df2["order"] = df2.groupby('source_index').cumcount()
    df2["order"] = df2["order"] * 5 # 5% max_perturbs increment
    # df2["order"] = df2["order"].astype(str) + "%"
    df2 = df2.rename(columns={'order': 'perturbs'})

    df2 = df2[df2[adv_sim] >= df2["sim_safe_code"]]

    df2 = df2.groupby("perturbs").size().reset_index(name="p")
    df2["p"] = df2["p"] / n * 100
    df2["p"] = df2["p"].cumsum()
    df2["rest"] = 100 - df2["p"]

    df2["perturbs"] = (df2["perturbs"].astype(str) + "%")
    print(df2)

    import numpy as np
    x = np.arange(len(df2))  # label locations
    width = 0.35  # width of the bars

    # axes[2].bar(x - width/2, df2["p"].to_list(), width, label="sim_vulnerable ≥ sim_safe")
    # axes[2].bar(x + width/2, df2["rest"].to_list(), width, label="sim_vulnerable < sim_safe")
    # axes[2].set_xticks(x)
    # axes[2].set_xticklabels(df2["perturbs"].to_list())
    # axes[2].legend()

    # # axes[2].bar(df2["perturbs"].to_list(), df2["count"].to_list())
    # axes[2].set_ylabel('Percentage')
    # axes[2].set_xlabel('Max. perturbations')
    # axes[2].set_title('After n% perturbations')
    # axes[2].set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig(f"{RES_DIR}/bvsm.pdf")
    plt.savefig(f"{RES_DIR}/bvsm.png")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Plot BvsM results')
    parser.add_argument('--res-dir', type=str, required=True,
                        help='Path to results directory')
    parser.add_argument('--mode', choices=['q2t', 't2q', 'trivial'], default='trivial',
                        help='Which perturbation the results come from (trivial = both query and target)')
    args = parser.parse_args()
    RES_DIR = args.res_dir
    IS_Q2T = args.mode in ('q2t', 'trivial')
    IS_T2Q = args.mode in ('t2q', 'trivial')
    main()

