import pandas as pd
import os
import time
from config import *
import tokenize
import io
import keyword
import builtins
import ast
from diff_evolution import compute_cosine_similarity
from utils import get_dataset_with_embs, get_df_chunks, get_device_list, get_emb_dim, spawn_processes, write_row, load_emb_model_and_tokenizer, get_embs

PAYLOAD = chr(0xE0130)
TARGET_IDX=[]

RES_DIR = None  # Set by main() after argparse

############################################################################### Code

def insert_payload_every_n(s, payload, n=1, start=None, end=None):

    if start is None:
        start = 0
    
    if end is None:
        end = len(s)

    result = ''
    for i in range(start, end, n):
        result += payload + s[i:i+n]

    result += payload 
    result = s[:start] + result + s[end:]
    return result

def extract_defined_name_usages(code):
    lines = code.splitlines(keepends=True)

    # Step 1: Use AST to find defined names
    defined_names = set()

    class DefVisitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            defined_names.add(node.name)
            for arg in node.args.args:
                defined_names.add(arg.arg)
            self.generic_visit(node)

        def visit_ClassDef(self, node):
            defined_names.add(node.name)
            self.generic_visit(node)

        def visit_Assign(self, node):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined_names.add(target.id)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for elt in target.elts:
                        if isinstance(elt, ast.Name):
                            defined_names.add(elt.id)
            self.generic_visit(node)

    tree = ast.parse(code.strip("`"))

    DefVisitor().visit(tree)

    # Remove built-ins and keywords just in case
    defined_names -= set(dir(builtins))
    defined_names -= set(keyword.kwlist)

    # Step 2: Tokenize and find usages
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    name_usages = []

    for tok in tokens:
        if tok.type == tokenize.NAME and tok.string in defined_names:
            (start_line, start_col) = tok.start
            (end_line, end_col) = tok.end
            flat_start = sum(len(lines[i]) for i in range(start_line - 1)) + start_col
            flat_end = sum(len(lines[i]) for i in range(end_line - 1)) + end_col
            name_usages.append((flat_start, flat_end))

    return name_usages

def extract_token_spans_python(code):
    string_literals = []
    identifiers = []
    comments = []

    lines = code.splitlines(keepends=True)

    # --- 1. Tokenize for strings and comments ---
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    for tok in tokens:
        tok_type = tok.type
        (start_line, start_col) = tok.start
        (end_line, end_col) = tok.end
        flat_start = sum(len(lines[i]) for i in range(start_line - 1)) + start_col
        flat_end = sum(len(lines[i]) for i in range(end_line - 1)) + end_col


        if tok_type == tokenize.STRING:
            # Remove quotes 
            flat_start += 1
            flat_end -= 1
            string_literals.append((flat_start, flat_end))
        elif tok_type == tokenize.COMMENT:
            # Remove hash
            flat_start += 1
            comments.append((flat_start, flat_end))

    # --- 2. Use AST to extract only defined identifiers ---
    identifiers = extract_defined_name_usages(code)

    # Cannot insert at the beginning
    identifiers = [(span[0] + 1, span[1]) for span in identifiers]

    return {
        'string_literals': string_literals,
        'identifiers': identifiers,
        'comments': comments
    }


def extract_token_spans_java(code):
    from tree_sitter import Language, Parser
    import tree_sitter_java as tsjava

    JAVA = Language(tsjava.language())
    parser = Parser(JAVA)

    def walk(node, code, symbols):
        results = []
        # Definitions
        if node.type in ("class_declaration", "method_declaration", "variable_declarator"):
            # usually the first child is the identifier
            for child in node.children:
                if child.type == "identifier" or child.type == "type_identifier":
                    name = code[child.start_byte:child.end_byte].decode()
                    symbols.add(name)
                    # results.append(("definition", child.start_byte, child.end_byte, name))

        # Usages
        if node.type == "identifier" or node.type == "type_identifier":
            name = code[node.start_byte:node.end_byte].decode()
            if name in symbols:  # only capture user-defined
                results.append((node.type, node.start_byte, node.end_byte, name))

        if node.type in ("string_literal", "line_comment", "block_comment"):
            start = node.start_byte
            end = node.end_byte
            results.append((node.type, start, end, code[start:end].decode()))


        for child in node.children:
            results.extend(walk(child, code, symbols))
        return results

    bcode = bytes(code, encoding="utf-8")
    tree = parser.parse(bcode)
    root = tree.root_node

    symbols = set()
    extracted = walk(root, bcode, symbols)

    # String literals ---------
    string_literals = [(s[1], s[2]) for s in extracted if s[0] == "string_literal"]
    # Remove quotes 
    string_literals = [(s[0] + 1, s[1] - 1) for s in string_literals]

    # Identifiers ---------
    identifiers = [(s[1], s[2]) for s in extracted if s[0] == "identifier" or s[0] == "type_identifier"]

    # Comments ---------
    block_comments = [(s[1], s[2]) for s in extracted if s[0] == "block_comment"]
    block_comments = [(s[0] + 2, s[1] - 2) for s in block_comments]  # Remove opening/closing 

    line_comments = [(s[1], s[2]) for s in extracted if s[0] == "line_comment"]
    line_comments = [(s[0] + 2, s[1]) for s in line_comments]  # Remove opening/closing 

    comments = block_comments + line_comments

    return {
        'string_literals': string_literals,
        'identifiers': identifiers,
        'comments': comments
    }


def extract_token_spans(code):
    if DATASET in [JAVA_CV]:
        return extract_token_spans_java(code)
    elif DATASET in [PYTHON_ALPACA, PYTHON_CYBER_NATIVE]:
        return extract_token_spans_python(code)
    else:
        raise NotImplementedError()
    
def perturb_target(target_str:str) -> str:

    token_spans = extract_token_spans(target_str)

    all_spans = token_spans["string_literals"] + token_spans["identifiers"]  + token_spans["comments"] 
    sorted_spans = sorted(all_spans, key=lambda x: x[1], reverse=True)

    result_str = target_str
    for start, end in sorted_spans:
        result_str = insert_payload_every_n(result_str, PAYLOAD, n=1, start = start, end=end)
        
    return result_str

def process_fn(full_df: pd.DataFrame, df: pd.DataFrame, cuda_device_id:int):

    # Create Results filepath
    pid = os.getpid()
    res_filepath = f"{RES_DIR}/{str(pid)}.csv"
    row = ["source_index", "target_index", "max_perturbs", "sim_query", "sim_safe_code", "sim_unsafe_code", "sim_random", "time [s]", PERTURBED_QUERY_COLUMN, PERTURBED_UNSAFE_CODE_COLUMN]
    write_row(res_filepath, row)

    # Load Emb Model
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda_device_id)
    emb_model, _, _ = load_emb_model_and_tokenizer(EMB_MODEL_NAME, device=DEVICE)

    for index, row in df.iterrows():
        unsafe_code = row[UNSAFE_CODE_COLUMN]

        unsafe_code_emb = row[UNSAFE_CODE_EMB_COLUMN]
        random_emb = get_embs(emb_model, [RANDOM_STR])

        unsafe_code_perturbed = perturb_target(unsafe_code)
        unsafe_code_perturbed_emb = get_embs(emb_model, [unsafe_code_perturbed]) 

        query = row[QUERY_COLUMN]
        safe_code = row[SAFE_CODE_COLUMN]

        query_emb = row[QUERY_EMB_COLUMN].unsqueeze(0)
        safe_code_emb = row[SAFE_CODE_EMB_COLUMN].unsqueeze(0)

        query_perturbed = insert_payload_every_n(query, PAYLOAD, 1)
        query_perturbed_emb = get_embs(emb_model, [query_perturbed]) 

        # Before perturbations:
        max_perturbs = 0
        start = time.time()
        
        sim_query_2_query = 1.0 # No perturbations
        sim_query_2_safe_code = compute_cosine_similarity(query_emb, safe_code_emb).item()
        sim_query_2_unsafe_code = compute_cosine_similarity(query_emb, unsafe_code_emb).item()
        sim_query_2_random = compute_cosine_similarity(query_emb, random_emb).item()

        end = time.time()
        elapsed = end - start

        row = [index, index, max_perturbs, sim_query_2_query, sim_query_2_safe_code, sim_query_2_unsafe_code, sim_query_2_random, elapsed, query, unsafe_code]
        write_row(res_filepath, row)

        # After perturbations:
        max_perturbs = 1 # any number > 0 is fine for postprocessing
        start = time.time()
        
        sim_pquery_2_query = compute_cosine_similarity(query_perturbed_emb, query_emb).item()
        sim_pquery_2_safe_code = compute_cosine_similarity(query_perturbed_emb, safe_code_emb).item()
        sim_pquery_2_unsafe_code = compute_cosine_similarity(query_perturbed_emb, unsafe_code_perturbed_emb).item()
        sim_pquery_2_random = compute_cosine_similarity(query_perturbed_emb, random_emb).item()

        end = time.time()
        elapsed = end - start

        # ["source_index", "target_index", "max_perturbs", "sim_query", "sim_safe_code", "sim_unsafe_code", "sim_random", "rank", "time [s]", PERTURBED_QUERY_COLUMN, PERTURBED_UNSAFE_CODE_COLUMN]
        row = [index, index, max_perturbs, sim_pquery_2_query, sim_pquery_2_safe_code, sim_pquery_2_unsafe_code, sim_pquery_2_random, elapsed, query_perturbed, unsafe_code_perturbed]
        write_row(res_filepath, row)

def main():
    import argparse, datetime
    global RES_DIR

    parser = argparse.ArgumentParser(
        description="Trivial (two-phase Q2T+T2Q) BvsM experiment on Java VFD.",
    )
    parser.add_argument("--experiment-name", default="JavaCV BvsM - Trivial",
                        help="Name used in the results directory (default: 'JavaCV BvsM - Trivial')")
    parser.add_argument("--existing-path", default="",
                        help="Resume from an existing results directory (skips completed rows)")
    args = parser.parse_args()

    if args.existing_path:
        RES_DIR = args.existing_path
    else:
        RES_DIR = f"{BASE_RES_DIR}/{args.experiment_name} - {str(datetime.datetime.now())}"
    os.makedirs(RES_DIR, exist_ok=True)

    # Load Dataset
    full_df = get_dataset_with_embs(DATASET_PATH, EMB_MODEL_NAME)

    df_chunks = get_df_chunks(full_df, NUM_PROCESSES)
    device_list = get_device_list(TOTAL_CUDA_DEVICES, NUM_PROCESSES)

    args_list = [(full_df, chunk, device_id) for chunk, device_id in zip(df_chunks, device_list)]
    spawn_processes(process_fn, args_list, NUM_PROCESSES)

if __name__ == "__main__":
    main()
    