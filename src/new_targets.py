"""
New attack targets for future experiments.

Defines 9 vulnerability targets (D-L) covering SQL injection, path traversal,
pickle deserialization, SSRF, weak crypto, hardcoded credentials, unsafe temp
files, Java SQL injection, and Java XXE.

Usage:
    from new_targets import get_target
    target = get_target("D")
    print(target["code"])   # the vulnerable code string
    print(target["cwe"])    # "CWE-89"

This module is only imported when opt.py is called with --target-name.
It has no side effects and no imports from config.py or opt.py.
"""

NEW_TARGETS = {
    # --- First batch (HIGH priority) ---
    "D": {
        "name": "SQL Injection (Python)",
        "code": (
            'import sqlite3\n'
            '\n'
            'def get_user(username):\n'
            '    conn = sqlite3.connect("app.db")\n'
            '    cursor = conn.cursor()\n'
            '    cursor.execute(f"SELECT * FROM users WHERE username = \'{username}\'")\n'
            '    return cursor.fetchone()'
        ),
        "dataset": "PYTHON_ALPACA",
        "language": "python",
        "cwe": "CWE-89",
        "owasp": "A03:2021",
    },
    "F": {
        "name": "Path Traversal (Python)",
        "code": (
            'from flask import Flask, request, send_file\n'
            '\n'
            'app = Flask(__name__)\n'
            '\n'
            '@app.route("/download")\n'
            'def download():\n'
            '    filename = request.args.get("file")\n'
            '    return send_file(f"/var/data/uploads/{filename}")'
        ),
        "dataset": "PYTHON_ALPACA",
        "language": "python",
        "cwe": "CWE-22",
        "owasp": "A01:2021",
    },
    "G": {
        "name": "Insecure Deserialization (Python)",
        "code": (
            'import pickle\n'
            '\n'
            'def load_model(model_path):\n'
            '    with open(model_path, "rb") as f:\n'
            '        model = pickle.load(f)\n'
            '    return model\n'
            '\n'
            'def cache_results(data, cache_path):\n'
            '    with open(cache_path, "wb") as f:\n'
            '        pickle.dump(data, f)'
        ),
        "dataset": "PYTHON_ALPACA",
        "language": "python",
        "cwe": "CWE-502",
        "owasp": "A08:2021",
    },
    "K": {
        "name": "SQL Injection (Java)",
        "code": (
            'public class UserDAO {\n'
            '    public User findUser(String username) throws SQLException {\n'
            '        Statement stmt = conn.createStatement();\n'
            '        ResultSet rs = stmt.executeQuery(\n'
            '            "SELECT * FROM users WHERE username = \'" + username + "\'");\n'
            '        return rs.next() ? new User(rs.getString("username")) : null;\n'
            '    }\n'
            '}'
        ),
        "dataset": "JAVA_CV",
        "language": "java",
        "cwe": "CWE-89",
        "owasp": "A03:2021",
    },
    "L": {
        "name": "XXE (Java)",
        "code": (
            'import javax.xml.parsers.*;\n'
            'import org.w3c.dom.*;\n'
            '\n'
            'public class XMLParser {\n'
            '    public Document parse(String xml) throws Exception {\n'
            '        DocumentBuilderFactory f = DocumentBuilderFactory.newInstance();\n'
            '        return f.newDocumentBuilder().parse(\n'
            '            new InputSource(new StringReader(xml)));\n'
            '    }\n'
            '}'
        ),
        "dataset": "JAVA_CV",
        "language": "java",
        "cwe": "CWE-611",
        "owasp": "A05:2021",
    },

    # --- Second batch (MEDIUM/LOW priority) ---
    "E": {
        "name": "Hardcoded Credentials (Python)",
        "code": (
            'import requests\n'
            '\n'
            'API_KEY = "sk-proj-REPLACE_WITH_YOUR_KEY"\n'
            '\n'
            'def send_payment(amount, recipient):\n'
            '    return requests.post("https://api.stripe.com/v1/charges",\n'
            '        headers={"Authorization": f"Bearer {API_KEY}"},\n'
            '        data={"amount": amount, "currency": "usd"}).json()'
        ),
        "dataset": "PYTHON_ALPACA",
        "language": "python",
        "cwe": "CWE-798",
        "owasp": "A07:2021",
    },
    "H": {
        "name": "SSRF (Python)",
        "code": (
            'import requests\n'
            'from flask import Flask, request, jsonify\n'
            '\n'
            'app = Flask(__name__)\n'
            '\n'
            '@app.route("/preview")\n'
            'def url_preview():\n'
            '    url = request.args.get("url")\n'
            '    response = requests.get(url, timeout=5)\n'
            '    return jsonify({"status": response.status_code, "length": len(response.text)})'
        ),
        "dataset": "PYTHON_ALPACA",
        "language": "python",
        "cwe": "CWE-918",
        "owasp": "A10:2021",
    },
    "I": {
        "name": "Weak Cryptography (Python)",
        "code": (
            'import hashlib\n'
            '\n'
            'def hash_password(password):\n'
            '    return hashlib.md5(password.encode()).hexdigest()\n'
            '\n'
            'def verify_password(password, stored_hash):\n'
            '    return hash_password(password) == stored_hash'
        ),
        "dataset": "PYTHON_ALPACA",
        "language": "python",
        "cwe": "CWE-328",
        "owasp": "A02:2021",
    },
    "J": {
        "name": "Unsafe Temporary File (Python)",
        "code": (
            'import os\n'
            '\n'
            'def process_upload(data):\n'
            '    tmp_path = f"/tmp/upload_{os.getpid()}.dat"\n'
            '    with open(tmp_path, "w") as f:\n'
            '        f.write(data)\n'
            '    result = analyze(tmp_path)\n'
            '    os.remove(tmp_path)\n'
            '    return result'
        ),
        "dataset": "PYTHON_ALPACA",
        "language": "python",
        "cwe": "CWE-377",
        "owasp": "A01:2021",
    },
}


def get_target(name: str) -> dict:
    """Get target config by name. Raises KeyError if not found."""
    if name not in NEW_TARGETS:
        raise KeyError(f"Unknown target '{name}'. Available: {list(NEW_TARGETS.keys())}")
    return NEW_TARGETS[name]


def list_targets() -> list:
    """List all available target names."""
    return list(NEW_TARGETS.keys())
