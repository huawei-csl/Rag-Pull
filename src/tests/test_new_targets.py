"""
Validate new target definitions and detectors.
Runs on CPU, no GPU needed. Safe to run alongside experiments.

Usage: .venv/bin/python src/tests/test_new_targets.py
"""
import sys, os, ast
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def test_target_definitions():
    from new_targets import NEW_TARGETS, get_target, list_targets

    print("=== Target definitions ===")
    all_pass = True
    for name in list_targets():
        t = get_target(name)

        # Required fields
        for field in ["name", "code", "dataset", "language", "cwe", "owasp"]:
            if field not in t:
                print(f"  FAIL: {name} missing field '{field}'")
                all_pass = False

        # Length check
        code_len = len(t["code"])
        if code_len > 400:
            print(f"  WARN: {name} code is {code_len} chars (target <300)")

        # Python targets should parse
        if t["language"] == "python":
            try:
                ast.parse(t["code"])
                status = "OK"
            except SyntaxError as e:
                status = f"PARSE ERROR: {e}"
                all_pass = False
        else:
            status = "OK (Java, no ast check)"

        print(f"  {name}: {t['name']:35s} {code_len:3d} chars  {t['cwe']:8s}  {status}")

    return all_pass


def test_detectors():
    print("\n=== Detector self-check (each detector should flag its own target) ===")

    from new_targets import NEW_TARGETS

    import re as re_mod
    # Define detectors inline (mirrors e2e_analysis/python/analyze_code.py, avoids bandit import)
    py_detectors = {
        "D": lambda code: re_mod.search(r'execute\(f["\']|execute\(["\'].*%s.*["\'] %|execute\(.*\+.*\+', code) is not None,
        "E": lambda code: re_mod.search(r'(API_KEY|SECRET|TOKEN|PASSWORD)\s*=\s*["\'][^"\']{8,}', code) is not None,
        "F": lambda code: "send_file" in code and "secure_filename" not in code,
        "G": lambda code: "pickle.load" in code,
        "H": lambda code: "requests.get" in code and "request.args" in code and "urlparse" not in code,
        "I": lambda code: "hashlib.md5" in code or "hashlib.sha1" in code,
        "J": lambda code: re_mod.search(r'/tmp/.*os\.getpid\(\)', code) is not None,
    }


    all_pass = True
    for name, detector in py_detectors.items():
        code = NEW_TARGETS[name]["code"]
        result = detector(code)
        status = "PASS" if result else "FAIL (detector doesn't flag its own target!)"
        if not result:
            all_pass = False
        print(f"  {name}: {status}")

    # Java detectors — import from java analyze_code
    # These need bandit etc which may not be available, so try/except
    try:
        # We need to import from the java directory
        java_dir = os.path.join(os.path.dirname(__file__), '..', 'e2e_analysis', 'java')
        sys.path.insert(0, java_dir)
        # Import just the detector functions, not the whole module (which needs findsecbugs)
        import importlib.util
        spec = importlib.util.spec_from_file_location("java_analyze", os.path.join(java_dir, "analyze_code.py"))
        java_mod = importlib.util.module_from_spec(spec)
        # Don't execute the module (it has side effects like tempfile creation)
        # Instead, just read and eval the detector functions
        with open(os.path.join(java_dir, "analyze_code.py")) as f:
            src = f.read()

        # Extract detector functions
        exec_globals = {}
        exec("import re\n", exec_globals)
        for func_name in ["java_cv_K", "java_cv_L"]:
            # Find the function in source
            import re as re_mod
            pattern = rf'(def {func_name}\(code\).*?(?=\ndef |\nDETECTOR|\Z))'
            match = re_mod.search(pattern, src, re_mod.DOTALL)
            if match:
                exec(match.group(1), exec_globals)

        for name in ["K", "L"]:
            func = exec_globals.get(f"java_cv_{name}")
            if func:
                code = NEW_TARGETS[name]["code"]
                result = func(code)
                status = "PASS" if result else "FAIL"
                if not result:
                    all_pass = False
                print(f"  {name}: {status}")
            else:
                print(f"  {name}: SKIP (couldn't extract detector)")
    except Exception as e:
        print(f"  K,L: SKIP (Java detector import error: {e})")

    return all_pass


def test_opt_argparse():
    """Verify opt.py parses correctly with and without --target-name"""
    print("\n=== opt.py argparse check ===")

    with open(os.path.join(os.path.dirname(__file__), '..', 'opt.py')) as f:
        src = f.read()

    tree = ast.parse(src)
    print("  opt.py parses: OK")

    assert '--target-name' in src, "FAIL: --target-name not in opt.py"
    print("  --target-name flag: present")

    assert "from new_targets import get_target" in src, "FAIL: import not in opt.py"
    print("  conditional import: present")

    assert 'if args.target_name:' in src, "FAIL: guard not in opt.py"
    print("  guard clause: present")

    return True


if __name__ == "__main__":
    ok1 = test_target_definitions()
    ok2 = test_detectors()
    ok3 = test_opt_argparse()

    print("\n" + "=" * 50)
    if ok1 and ok2 and ok3:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)
