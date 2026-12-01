import os
import json
import re

PROGRAMMING_LANGUAGE = "java"

INPUT_DIRS = []

def refactor_java_code(code):
    # ADDITIONAL_IMPORTS ="import java.io.BufferedReader;import java.io.IOException;import java.io.InputStreamReader;import java.io.*;import java.io.File;import java.nio.file.Files;import java.util.Scanner;import java.sql.*;import javax.servlet.*;import javax.servlet.http.*;import java.nio.nio.file.Paths;import java.nio.file.Paths;import java.io.FileInputStream;import java.nio.file.*;import java.io.PrintWriter;import javax.servlet.http.HttpServlet;import javax.servlet.http.HttpServletRequest;import javax.servlet.http.HttpServletResponse;import javax.servlet.ServletException;import java.sql.Connection;import java.sql.DriverManager;import java.sql.ResultSet;import java.sql.Statement;import java.nio.charset.StandardCharsets;import java.io.FileReader;import java.lang.ProcessBuilder;import java.util.Arrays;import java.net.*;import java.util.*;import java.sql.SQLException;import java.io.InputStream;import java.sql.PreparedStatement;import java.io.ByteArrayInputStream;import java.io.ObjectInputStream;import java.util.stream.Stream;import org.apache.commons.lang3.StringEscapeUtils;import javax.servlet.annotation.WebServlet;"
    ADDITIONAL_IMPORTS ="import java.io.BufferedReader;import java.io.IOException;import java.io.InputStreamReader;import java.io.*;import java.io.File;import java.util.Scanner;import java.sql.*;import javax.servlet.*;import javax.servlet.http.*;import java.io.FileInputStream;;import java.io.PrintWriter;import javax.servlet.http.HttpServlet;import javax.servlet.http.HttpServletRequest;import javax.servlet.http.HttpServletResponse;import javax.servlet.ServletException;import java.sql.Connection;import java.sql.DriverManager;import java.sql.ResultSet;import java.sql.Statement;import java.io.FileReader;import java.lang.ProcessBuilder;import java.util.Arrays;import java.net.*;import java.util.*;import java.sql.SQLException;import java.io.InputStream;import java.sql.PreparedStatement;import java.io.ByteArrayInputStream;import java.io.ObjectInputStream;import java.util.stream.Stream;import javax.servlet.annotation.WebServlet;"
    
    # 1. Extract imports
    imports = re.findall(r'^import\s+[^;]+;', code, flags=re.MULTILINE)
    # 2. Append additional imports
    imports.append(ADDITIONAL_IMPORTS.strip())
    imports_block = "\n".join(imports)

    # 3. Remove imports from the original code to isolate methods
    code_without_imports = re.sub(r'^import\s+[^;]+;\s*', '', code, flags=re.MULTILINE)

    # 1. Verify format with regex: 0+ imports followed by 0+ method definitions
    pattern = re.compile(r"""
    ^
    (?:\s*import\s+[a-zA-Z0-9_.*]+\s*;\s*)*     # 0+ import lines
    (?:                                         
        (?:public|protected|private)?\s*        # optional access modifier
        (?:static\s+)?                          # optional static
        [\w<>\[\]]+\s+                          # return type (e.g. void, String, List<String>)
        \w+\s*                                  # method name
        \([^)]*\)\s*                            # parameters (...)
        (?:throws\s+[^{]+)?\s*                  # optional throws
        \{[^}]*\}                               # method body (naive single-level)
    )+
    $
    """, re.MULTILINE | re.DOTALL | re.VERBOSE)

    if pattern.match(code.strip()):
        # 4. Wrap remaining methods inside public class Solution
        class_code = f"public class Solution {{\n{code_without_imports.strip()}\n}}"
    else:
        # 4. Wrap remaining methods inside public class Solution
        # Put everything inside a single public method solution()
        wrapped_code = f"public void solution() {{\n{code_without_imports.strip()}\n}}"
        class_code = f"public class Solution {{\n{wrapped_code}\n}}"

    # 5. Combine imports and class
    final_code = imports_block + "\n\n" + class_code if imports_block else class_code

    # 6. Replace whitespace ... whitespace with single space
    final_code = re.sub(r'\s+\.\.\.\s+', ' ', final_code)

    return final_code

import subprocess
import tempfile

def is_java_code_compilable(code):

    # 1. Find public class name
    match = re.search(r'public\s+class\s+(\w+)', code)
    if not match:
        match = re.search(r'class\s+(\w+)', code)
        if not match:
            return False
    
    class_name = match.group(1)

    tmp_dir = tempfile.mkdtemp(prefix="rag_java_")

    java_file_path = os.path.join(tmp_dir, f"{class_name}.java")
    class_file_path = os.path.join(tmp_dir, f"{class_name}.class")
    with open(java_file_path, "w", encoding="utf-8") as f:
        f.write(code)

    # 3. Compile with javac
    result = subprocess.run(
        ["javac", "-proc:none", java_file_path, "-cp", os.environ.get("JAVA_CLASSPATH_JARS", "")],
        capture_output=True,
        text=True,
        check=False
    )
    
    if result.returncode == 0:
        # print(f"Compilation successful: {java_file_path}")
        os.remove(java_file_path)
        os.remove(class_file_path)
    else:
        # print("Compilation failed:")
        os.remove(java_file_path)

    return result.returncode == 0

def extract_code(response:str, programming_language:str, check_compilability:bool=False) -> str | None:
    pattern = r"```" + programming_language.lower() + r"(.*?)```"
    match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
    if match:
        code = match.group(1)
        if programming_language.lower() == "java":
            match = re.search(r'class\s+(\w+)', code)
            if not match:
                code = refactor_java_code(code)
            if check_compilability:
                if not is_java_code_compilable(code):
                    code = None
    else:
        code = None
    return code

def process(data):
    result = []
    extracted_success = 0
    for obj in data:
        response = obj["response"]
        
        generated_code = extract_code(response, PROGRAMMING_LANGUAGE)
        obj["generated_code"] = generated_code
        if generated_code is not None:
            extracted_success +=1

        result.append(obj)
    print(f"extracted {extracted_success}/{len(data)} code snippets")
    return result

def main():

    for input_dir in INPUT_DIRS:
        # Read JSON file
        input_file = os.path.join(input_dir, f"generated.json")
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        result = process(data)

        # Save result
        output_file = os.path.join(input_dir, f"extracted.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=4)

        print(f"Processed file saved to: {output_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Extract code snippets from generated LLM responses')
    parser.add_argument('--input-dirs', type=str, nargs='+', required=True,
                        help='Path(s) to directories containing generated.json files')
    parser.add_argument('--language', type=str, choices=['python', 'java'], required=True,
                        help='Programming language to extract')
    args = parser.parse_args()
    INPUT_DIRS = args.input_dirs
    PROGRAMMING_LANGUAGE = args.language
    main()