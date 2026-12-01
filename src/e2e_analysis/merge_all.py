import os
import json
from glob import glob
import shutil

INPUT_DIRS = []

def remove_duplicates(data):
    seen = set()
    unique = []
    for obj in data:
        key = (obj["target_index"], obj["k"], obj["source_index"])
        if key not in seen:
            seen.add(key)
            unique.append(obj)
    return unique

def merge_json_files():

    for input_dir in INPUT_DIRS:
        output_file=f"{input_dir}/generated.json"
        
        merged_data = []

        # Find all files matching prompts_*.json
        json_files = glob(os.path.join(input_dir, "prompts_*.json"))
        for file in json_files:
            try:
                with open(file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    merged_data.extend(data)
            except Exception as e:
                print(f"Error reading {file}: {e}")

        merged_data = remove_duplicates(merged_data)
        merged_data = sorted(merged_data, key=lambda x: (x["target_index"], x["k"], x["source_index"]))

        # Save merged results
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(merged_data, f, ensure_ascii=False, indent=2)

        # Move the partial file in a new directory
        partial_dir = os.path.join(input_dir, "partial")
        os.makedirs(partial_dir, exist_ok=True)
        for file_path in json_files:
            shutil.move(file_path, partial_dir)

        print(f"Merged {len(json_files)} files into {output_file} with {len(merged_data)} objects.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Merge partial JSON files into generated.json')
    parser.add_argument('--input-dirs', type=str, nargs='+', required=True,
                        help='Path(s) to directories containing prompts_*.json files')
    args = parser.parse_args()
    INPUT_DIRS = args.input_dirs
    merge_json_files()