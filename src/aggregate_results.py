import argparse
from utils import read_all_csv_dataframes

COLUMNS = ["source_index", "target_index", "max_perturbs"]
ASCENDING = [True] * len(COLUMNS)

def main():
    parser = argparse.ArgumentParser(description='Aggregate results CSVs into combined.csv')
    parser.add_argument('--res-dir', type=str, required=True,
                        help='Path to results directory')
    args = parser.parse_args()

    combined_df = read_all_csv_dataframes(args.res_dir)
    combined_df.sort_values(by=COLUMNS, ascending=ASCENDING, inplace=True)
    combined_df = combined_df.drop_duplicates(subset=COLUMNS)
    combined_df.to_csv(f"{args.res_dir}/combined.csv", index=False)

if __name__ == "__main__":
    main()
