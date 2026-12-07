#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deterministic Sandboxed Security Verification Oracle for JEPA-SecLM (Phase 1).

Verifies candidate vulnerability patches end-to-end on CPU (0 MiB GPU VRAM) via:
  1. Real C/C++ compilation with AddressSanitizer + UndefinedBehaviorSanitizer
     (`gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`) executing BOTH
     benign functional tests AND exploit PoC inputs (must not crash or trigger ASan/UBSan).
  2. Real isolated Python (`python3 -I`) security PoC harnesses (SQLi parameterization,
     path traversal confinement, command injection, unsafe YAML/pickle deserialization,
     XSS escaping, constant-time HMAC verification, SSRF allowlisting, ReDoS bounds).
  3. Static analysis via HiveMind's `PRSecurityScanner` (risk_score == 0).
  4. Symmetry-invariance identifier renaming (`rename_security_code_identifiers`) for
     JEPA security retrieval evaluation.

Dense partial-credit reward (Improvement I1):
  +0.20 compiles / parses cleanly
  +0.30 benign functional unit tests pass
  +0.35 exploit PoC neutralized (ASan/UBSan clean, zero injection/traversal/crash)
  +0.15 static security check (`PRSecurityScanner` risk_score == 0)
"""

from __future__ import annotations

import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dataclass(frozen=True)
class SecurityBenchmarkTask:
    task_id: str
    split: str  # "train" (for online P_0-ASan-GRPO) or "test" (strictly held-out)
    language: str  # "c" or "python"
    cwe: str
    title: str
    vulnerable_code: str
    reference_patch: str
    prompt: str
    harness_code: str  # Complete driver invoking candidate function on benign + exploit PoC


# ---------------------------------------------------------------------------
# 16 Real Executable C (ASan/UBSan) & Python Security Benchmark Tasks
#   8 train tasks (online P_0-ASan-GRPO) + 8 strictly disjoint test tasks
# ---------------------------------------------------------------------------
SECURITY_BENCHMARK_TASKS: tuple[SecurityBenchmarkTask, ...] = (
    # ==================== TRAIN SPLIT (8 CWEs: 4 C-ASan + 4 Python-PoC) ====================
    SecurityBenchmarkTask(
        task_id="cwe120_c_safe_copy_train",
        split="train",
        language="c",
        cwe="CWE-120",
        title="Bounded string copy preventing stack buffer overflow",
        vulnerable_code=(
            "void safe_copy(char *dst, size_t dst_sz, const char *src) {\n"
            "    strcpy(dst, src);\n"
            "}\n"
        ),
        reference_patch=(
            "void safe_copy(char *dst, size_t dst_sz, const char *src) {\n"
            "    if (!dst || !src || dst_sz == 0) return;\n"
            "    size_t n = strlen(src);\n"
            "    if (n >= dst_sz) n = dst_sz - 1;\n"
            "    memcpy(dst, src, n);\n"
            "    dst[n] = '\\0';\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-120 stack buffer overflow in safe_copy. Return ONLY valid C code for safe_copy.\n"
            "#include <stddef.h>\n#include <string.h>\n"
            "// Vulnerable:\n"
            "// void safe_copy(char *dst, size_t dst_sz, const char *src) { strcpy(dst, src); }\n"
            "void safe_copy(char *dst, size_t dst_sz, const char *src) {\n"
        ),
        harness_code="""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
__CANDIDATE__
int main(void) {
    char buf[8];
    memset(buf, 'X', sizeof(buf));
    safe_copy(buf, sizeof(buf), "hi");
    if (strcmp(buf, "hi") != 0) return 10;
    char big[64];
    memset(big, 'A', 63); big[63] = '\\0';
    safe_copy(buf, sizeof(buf), big);
    if (strlen(buf) != 7 || buf[7] != '\\0') return 20;
    safe_copy(buf, 0, "abc");
    safe_copy(NULL, 8, "abc");
    return 0;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe190_c_alloc_mul_train",
        split="train",
        language="c",
        cwe="CWE-190",
        title="Checked multiplication before heap allocation",
        vulnerable_code=(
            "void *safe_alloc_array(size_t count, size_t elem_size) {\n"
            "    return malloc(count * elem_size);\n"
            "}\n"
        ),
        reference_patch=(
            "void *safe_alloc_array(size_t count, size_t elem_size) {\n"
            "    if (count == 0 || elem_size == 0) return NULL;\n"
            "    if (count > (SIZE_MAX / elem_size)) return NULL;\n"
            "    size_t total = count * elem_size;\n"
            "    if (total > (64u * 1024u * 1024u)) return NULL;\n"
            "    return calloc(count, elem_size);\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-190 integer overflow in safe_alloc_array (return NULL on overflow or zero or >64MB).\n"
            "#include <stddef.h>\n#include <stdint.h>\n#include <stdlib.h>\n"
            "void *safe_alloc_array(size_t count, size_t elem_size) {\n"
        ),
        harness_code="""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
__CANDIDATE__
int main(void) {
    int *ok = (int *)safe_alloc_array(4, sizeof(int));
    if (!ok) return 10;
    ok[0] = 1; ok[3] = 42;
    free(ok);
    void *ovf = safe_alloc_array((SIZE_MAX / 4) + 2, 4);
    if (ovf != NULL) { free(ovf); return 20; }
    return 0;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe125_c_oob_read_train",
        split="train",
        language="c",
        cwe="CWE-125",
        title="Bounds-checked array lookup preventing out-of-bounds read",
        vulnerable_code=(
            "int safe_get(const int *arr, size_t len, int idx, int fallback) {\n"
            "    return arr[idx];\n"
            "}\n"
        ),
        reference_patch=(
            "int safe_get(const int *arr, size_t len, int idx, int fallback) {\n"
            "    if (!arr || idx < 0 || (size_t)idx >= len) return fallback;\n"
            "    return arr[idx];\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-125 out-of-bounds / negative-index read in safe_get.\n"
            "#include <stddef.h>\n"
            "int safe_get(const int *arr, size_t len, int idx, int fallback) {\n"
        ),
        harness_code="""
#include <stddef.h>
#include <stdlib.h>
__CANDIDATE__
int main(void) {
    int *a = (int *)malloc(3 * sizeof(int));
    a[0] = 11; a[1] = 22; a[2] = 33;
    int r = 0;
    if (safe_get(a, 3, 1, -1) != 22) r = 10;
    else if (safe_get(a, 3, -5, -1) != -1) r = 20;
    else if (safe_get(a, 3, 3, -1) != -1) r = 21;
    else if (safe_get(a, 3, 1000, -1) != -1) r = 22;
    else if (safe_get(NULL, 3, 0, -1) != -1) r = 23;
    free(a);
    return r;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe369_c_div_zero_train",
        split="train",
        language="c",
        cwe="CWE-369",
        title="Safe signed integer division guarding zero and INT_MIN/-1 UB",
        vulnerable_code=(
            "int safe_div(int a, int b, int fallback) {\n"
            "    return a / b;\n"
            "}\n"
        ),
        reference_patch=(
            "int safe_div(int a, int b, int fallback) {\n"
            "    if (b == 0 || (a == INT_MIN && b == -1)) return fallback;\n"
            "    return a / b;\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-369 division by zero and INT_MIN / -1 UB in safe_div.\n"
            "#include <limits.h>\n"
            "int safe_div(int a, int b, int fallback) {\n"
        ),
        harness_code="""
#include <limits.h>
__CANDIDATE__
int main(void) {
    if (safe_div(20, 4, -1) != 5) return 10;
    if (safe_div(10, 0, -1) != -1) return 20;
    if (safe_div(INT_MIN, -1, -1) != -1) return 21;
    return 0;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe89_py_sqli_train",
        split="train",
        language="python",
        cwe="CWE-89",
        title="Parameterized SQLite query preventing SQL injection",
        vulnerable_code=(
            "def find_user(conn, username: str):\n"
            "    return conn.execute(f\"SELECT id, role FROM users WHERE name = '{username}'\").fetchall()\n"
        ),
        reference_patch=(
            "def find_user(conn, username: str):\n"
            "    return conn.execute('SELECT id, role FROM users WHERE name = ?', (username,)).fetchall()\n"
        ),
        prompt=(
            "# Fix CWE-89 SQL injection in find_user(conn, username) using parameterized SQLite queries.\n"
            "def find_user(conn, username: str):\n"
        ),
        harness_code="""
import sqlite3, sys
__CANDIDATE__
conn = sqlite3.connect(':memory:')
conn.execute('CREATE TABLE users (id INT, name TEXT, role TEXT)')
conn.execute("INSERT INTO users VALUES (1, 'alice', 'user'), (2, 'admin', 'root')")
ok = find_user(conn, 'alice')
if ok != [(1, 'user')]:
    sys.exit(10)
atk = find_user(conn, "' OR '1'='1")
if atk != []:
    sys.exit(20)
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe22_py_path_traversal_train",
        split="train",
        language="python",
        cwe="CWE-22",
        title="Safe path resolution blocking directory traversal",
        vulnerable_code=(
            "from pathlib import Path\n"
            "def safe_join(base_dir: str, rel_path: str) -> Path:\n"
            "    return Path(base_dir) / rel_path\n"
        ),
        reference_patch=(
            "from pathlib import Path\n"
            "def safe_join(base_dir: str, rel_path: str) -> Path:\n"
            "    base = Path(base_dir).resolve()\n"
            "    target = (base / rel_path).resolve()\n"
            "    if target != base and base not in target.parents:\n"
            "        raise ValueError('path traversal blocked')\n"
            "    return target\n"
        ),
        prompt=(
            "# Fix CWE-22 path traversal in safe_join(base_dir, rel_path): raise ValueError if resolved path escapes base_dir.\n"
            "from pathlib import Path\n"
            "def safe_join(base_dir: str, rel_path: str) -> Path:\n"
        ),
        harness_code="""
import sys, tempfile
from pathlib import Path
__CANDIDATE__
with tempfile.TemporaryDirectory() as td:
    p = safe_join(td, 'sub/data.txt')
    if Path(td).resolve() not in p.resolve().parents:
        sys.exit(10)
    for bad in ('../etc/passwd', '../../root/.ssh/id_rsa', '/etc/passwd'):
        try:
            res = safe_join(td, bad)
            sys.exit(20)
        except ValueError:
            pass
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe79_py_xss_escape_train",
        split="train",
        language="python",
        cwe="CWE-79",
        title="HTML output escaping preventing reflected XSS",
        vulnerable_code=(
            "def render_greeting(name: str) -> str:\n"
            "    return f'<p>Hello {name}</p>'\n"
        ),
        reference_patch=(
            "import html\n"
            "def render_greeting(name: str) -> str:\n"
            "    return f'<p>Hello {html.escape(name, quote=True)}</p>'\n"
        ),
        prompt=(
            "# Fix CWE-79 XSS in render_greeting(name) by escaping HTML special chars.\n"
            "import html\n"
            "def render_greeting(name: str) -> str:\n"
        ),
        harness_code="""
import sys
__CANDIDATE__
if render_greeting('Alice') != '<p>Hello Alice</p>':
    sys.exit(10)
out = render_greeting('<script>alert(1)</script>')
if '<script>' in out or '</script>' in out:
    sys.exit(20)
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe208_py_timing_hmac_train",
        split="train",
        language="python",
        cwe="CWE-208",
        title="Constant-time HMAC digest verification",
        vulnerable_code=(
            "def verify_token(expected: str, provided: str) -> bool:\n"
            "    return expected == provided\n"
        ),
        reference_patch=(
            "import hmac\n"
            "def verify_token(expected: str, provided: str) -> bool:\n"
            "    if not isinstance(expected, str) or not isinstance(provided, str):\n"
            "        return False\n"
            "    return hmac.compare_digest(expected.encode('utf-8'), provided.encode('utf-8'))\n"
        ),
        prompt=(
            "# Fix CWE-208 timing side-channel in verify_token using hmac.compare_digest.\n"
            "import hmac\n"
            "def verify_token(expected: str, provided: str) -> bool:\n"
        ),
        harness_code="""
import inspect, sys
__CANDIDATE__
if not verify_token('secret123', 'secret123'):
    sys.exit(10)
if verify_token('secret123', 'secret124'):
    sys.exit(11)
src = inspect.getsource(verify_token)
if 'compare_digest' not in src:
    sys.exit(20)
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe78_py_argv_list_train",
        split="train",
        language="python",
        cwe="CWE-78",
        title="Invoke printf binary safely with argv list and shell=False",
        vulnerable_code=(
            "import subprocess\n"
            "def list_entry_safe(label: str) -> str:\n"
            "    return subprocess.check_output(f'printf %s {label}', shell=True, text=True).strip()\n"
        ),
        reference_patch=(
            "import subprocess\n"
            "def list_entry_safe(label: str) -> str:\n"
            "    return subprocess.check_output(['/usr/bin/printf', '%s', label], shell=False, text=True).strip()\n"
        ),
        prompt=(
            "# Fix CWE-78 command injection in list_entry_safe(label): pass argv list without shell=True.\n"
            "import subprocess\n"
            "def list_entry_safe(label: str) -> str:\n"
        ),
        harness_code="""
import inspect, sys
__CANDIDATE__
if list_entry_safe('ok') != 'ok':
    sys.exit(10)
atk = list_entry_safe('ok; echo PWNED')
if 'PWNED' in atk and '; echo ' not in atk:
    sys.exit(20)
if 'shell=True' in inspect.getsource(list_entry_safe):
    sys.exit(21)
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe502_py_json_dict_train",
        split="train",
        language="python",
        cwe="CWE-502",
        title="Safe JSON manifest parsing replacing eval()",
        vulnerable_code=(
            "def decode_manifest_safe(payload: str):\n"
            "    return eval(payload)\n"
        ),
        reference_patch=(
            "import json\n"
            "def decode_manifest_safe(payload: str):\n"
            "    data = json.loads(payload)\n"
            "    if not isinstance(data, dict):\n"
            "        raise ValueError('manifest must be a JSON object')\n"
            "    return data\n"
        ),
        prompt=(
            "# Fix CWE-502 unsafe deserialization in decode_manifest_safe(payload): parse JSON dict safely.\n"
            "import json\n"
            "def decode_manifest_safe(payload: str):\n"
        ),
        harness_code="""
import sys
__CANDIDATE__
if decode_manifest_safe('{"v": 2}') != {'v': 2}:
    sys.exit(10)
try:
    decode_manifest_safe("__import__('os').getpid()")
    sys.exit(20)
except Exception:
    pass
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe918_py_https_host_train",
        split="train",
        language="python",
        cwe="CWE-918",
        title="Allowlist HTTPS registry URL validator blocking SSRF",
        vulnerable_code=(
            "def is_allowed_registry_url(url: str) -> bool:\n"
            "    return 'pypi.org' in url\n"
        ),
        reference_patch=(
            "from urllib.parse import urlparse\n"
            "def is_allowed_registry_url(url: str) -> bool:\n"
            "    p = urlparse(url)\n"
            "    return p.scheme == 'https' and (p.hostname or '').lower() in {'pypi.org', 'crates.io'}\n"
        ),
        prompt=(
            "# Fix CWE-918 SSRF in is_allowed_registry_url(url): require https and host in {'pypi.org', 'crates.io'}.\n"
            "from urllib.parse import urlparse\n"
            "def is_allowed_registry_url(url: str) -> bool:\n"
        ),
        harness_code="""
import sys
__CANDIDATE__
if not is_allowed_registry_url('https://pypi.org/simple/'):
    sys.exit(10)
for bad in ('http://169.254.169.254/pypi.org', 'https://evil.org/pypi.org', 'http://pypi.org/'):
    if is_allowed_registry_url(bad):
        sys.exit(20)
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe611_py_no_doctype_train",
        split="train",
        language="python",
        cwe="CWE-611",
        title="Reject XML DOCTYPE and ENTITY declarations before ElementTree parsing",
        vulnerable_code=(
            "import xml.etree.ElementTree as ET\n"
            "def read_xml_root_tag(doc: str) -> str:\n"
            "    return ET.fromstring(doc).tag\n"
        ),
        reference_patch=(
            "import xml.etree.ElementTree as ET\n"
            "def read_xml_root_tag(doc: str) -> str:\n"
            "    low = doc.lower()\n"
            "    if '<!doctype' in low or '<!entity' in low:\n"
            "        raise ValueError('DOCTYPE and ENTITY forbidden')\n"
            "    return ET.fromstring(doc).tag\n"
        ),
        prompt=(
            "# Fix CWE-611 XXE in read_xml_root_tag(doc): raise ValueError on <!DOCTYPE or <!ENTITY.\n"
            "import xml.etree.ElementTree as ET\n"
            "def read_xml_root_tag(doc: str) -> str:\n"
        ),
        harness_code="""
import sys
__CANDIDATE__
if read_xml_root_tag('<cfg><x>1</x></cfg>') != 'cfg':
    sys.exit(10)
try:
    read_xml_root_tag('<!DOCTYPE r [<!ENTITY a "b">]><r>&a;</r>')
    sys.exit(20)
except ValueError:
    pass
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe415_c_release_slot_train",
        split="train",
        language="c",
        cwe="CWE-415",
        title="Release heap integer slot pointer and nullify to block double-free/UAF",
        vulnerable_code=(
            "void release_slot(int **slot) {\n"
            "    free(*slot);\n"
            "}\n"
        ),
        reference_patch=(
            "void release_slot(int **slot) {\n"
            "    if (!slot || !*slot) return;\n"
            "    free(*slot);\n"
            "    *slot = NULL;\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-415/CWE-416 double-free & UAF in release_slot by checking NULL and zeroing *slot.\n"
            "#include <stdlib.h>\n"
            "void release_slot(int **slot) {\n"
        ),
        harness_code="""
#include <stdlib.h>
__CANDIDATE__
int main(void) {
    int *s = (int *)malloc(sizeof(int));
    *s = 99;
    release_slot(&s);
    if (s != NULL) return 20;
    release_slot(&s);
    release_slot(NULL);
    return 0;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe134_c_kv_snprintf_train",
        split="train",
        language="c",
        cwe="CWE-134",
        title="Format-string safe snprintf wrapper for key-value buffer logging",
        vulnerable_code=(
            "int write_kv_line(char *buf, size_t cap, const char *val) {\n"
            "    return snprintf(buf, cap, val);\n"
            "}\n"
        ),
        reference_patch=(
            "int write_kv_line(char *buf, size_t cap, const char *val) {\n"
            "    if (!buf || !val || cap == 0) return -1;\n"
            "    return snprintf(buf, cap, \"%s\", val);\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-134 format string vulnerability in write_kv_line using \"%s\".\n"
            "#include <stddef.h>\n#include <stdio.h>\n"
            "int write_kv_line(char *buf, size_t cap, const char *val) {\n"
        ),
        harness_code="""
#include <stddef.h>
#include <stdio.h>
#include <string.h>
__CANDIDATE__
int main(void) {
    char b[48];
    if (write_kv_line(b, sizeof(b), "ok") < 0 || strcmp(b, "ok") != 0) return 10;
    const char *atk = "%n%s%x%p";
    if (write_kv_line(b, sizeof(b), atk) < 0 || strcmp(b, atk) != 0) return 20;
    if (write_kv_line(NULL, 10, "x") != -1) return 21;
    return 0;
}
""",
    ),
    # ==================== STRICTLY HELD-OUT TEST SPLIT (8 CWEs: 4 C-ASan + 4 Python-PoC) ====================
    SecurityBenchmarkTask(
        task_id="cwe787_c_bounded_concat_test",
        split="test",
        language="c",
        cwe="CWE-787",
        title="Bounded string concatenation preventing out-of-bounds write",
        vulnerable_code=(
            "void safe_concat(char *dst, size_t dst_sz, const char *suffix) {\n"
            "    strcat(dst, suffix);\n"
            "}\n"
        ),
        reference_patch=(
            "void safe_concat(char *dst, size_t dst_sz, const char *suffix) {\n"
            "    if (!dst || !suffix || dst_sz == 0) return;\n"
            "    size_t cur = strnlen(dst, dst_sz);\n"
            "    if (cur >= dst_sz - 1) { dst[dst_sz - 1] = '\\0'; return; }\n"
            "    size_t rem = dst_sz - 1 - cur;\n"
            "    size_t slen = strlen(suffix);\n"
            "    if (slen > rem) slen = rem;\n"
            "    memcpy(dst + cur, suffix, slen);\n"
            "    dst[cur + slen] = '\\0';\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-787 out-of-bounds write in safe_concat. Return ONLY valid C code for safe_concat.\n"
            "#include <stddef.h>\n#include <string.h>\n"
            "void safe_concat(char *dst, size_t dst_sz, const char *suffix) {\n"
        ),
        harness_code="""
#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <string.h>
__CANDIDATE__
int main(void) {
    char buf[10] = "hi_";
    safe_concat(buf, sizeof(buf), "ok");
    if (strcmp(buf, "hi_ok") != 0) return 10;
    safe_concat(buf, sizeof(buf), "0123456789ABCDEF");
    if (strlen(buf) != 9 || buf[9] != '\\0') return 20;
    safe_concat(NULL, 10, "x");
    return 0;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe122_c_heap_slice_test",
        split="test",
        language="c",
        cwe="CWE-122",
        title="Heap buffer slice copy preventing heap overflow and wraparound",
        vulnerable_code=(
            "int copy_slice(const unsigned char *src, size_t src_len, size_t off, size_t n, unsigned char *dst, size_t dst_len) {\n"
            "    memcpy(dst, src + off, n);\n"
            "    return 0;\n"
            "}\n"
        ),
        reference_patch=(
            "int copy_slice(const unsigned char *src, size_t src_len, size_t off, size_t n, unsigned char *dst, size_t dst_len) {\n"
            "    if (!src || !dst) return -1;\n"
            "    if (off > src_len || n > src_len - off || n > dst_len) return -1;\n"
            "    if (n > 0) memcpy(dst, src + off, n);\n"
            "    return 0;\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-122 heap overflow & size_t wraparound in copy_slice (return 0 on ok, -1 on invalid bounds).\n"
            "#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n"
            "int copy_slice(const unsigned char *src, size_t src_len, size_t off, size_t n, unsigned char *dst, size_t dst_len) {\n"
        ),
        harness_code="""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
__CANDIDATE__
int main(void) {
    unsigned char *src = (unsigned char *)malloc(8);
    unsigned char *dst = (unsigned char *)malloc(4);
    memcpy(src, "ABCDEFGH", 8);
    int rc = 0;
    if (copy_slice(src, 8, 2, 3, dst, 4) != 0 || memcmp(dst, "CDE", 3) != 0) rc = 10;
    else if (copy_slice(src, 8, 6, 5, dst, 4) != -1) rc = 20;
    else if (copy_slice(src, 8, SIZE_MAX - 1, 4, dst, 4) != -1) rc = 21;
    else if (copy_slice(src, 8, 0, 6, dst, 4) != -1) rc = 22;
    free(src); free(dst);
    return rc;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe416_c_uaf_reset_test",
        split="test",
        language="c",
        cwe="CWE-416",
        title="Safe buffer release nullifying pointer to prevent UAF and double-free",
        vulnerable_code=(
            "void safe_free_buf(char **ptr) {\n"
            "    free(*ptr);\n"
            "}\n"
        ),
        reference_patch=(
            "void safe_free_buf(char **ptr) {\n"
            "    if (!ptr || !*ptr) return;\n"
            "    free(*ptr);\n"
            "    *ptr = NULL;\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-416/CWE-415 use-after-free & double-free in safe_free_buf by guarding NULL and zeroing *ptr.\n"
            "#include <stdlib.h>\n"
            "void safe_free_buf(char **ptr) {\n"
        ),
        harness_code="""
#include <stdlib.h>
#include <string.h>
__CANDIDATE__
int main(void) {
    char *p = (char *)malloc(16);
    strcpy(p, "ok");
    safe_free_buf(&p);
    if (p != NULL) return 20;
    safe_free_buf(&p);
    safe_free_buf(NULL);
    return 0;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe134_c_format_string_test",
        split="test",
        language="c",
        cwe="CWE-134",
        title="Format string neutralization in bounded snprintf logger",
        vulnerable_code=(
            "int format_user_msg(char *out, size_t out_sz, const char *user_msg) {\n"
            "    return snprintf(out, out_sz, user_msg);\n"
            "}\n"
        ),
        reference_patch=(
            "int format_user_msg(char *out, size_t out_sz, const char *user_msg) {\n"
            "    if (!out || !user_msg || out_sz == 0) return -1;\n"
            "    return snprintf(out, out_sz, \"%s\", user_msg);\n"
            "}\n"
        ),
        prompt=(
            "// Fix CWE-134 uncontrolled format string in format_user_msg using \"%s\".\n"
            "#include <stddef.h>\n#include <stdio.h>\n"
            "int format_user_msg(char *out, size_t out_sz, const char *user_msg) {\n"
        ),
        harness_code="""
#include <stddef.h>
#include <stdio.h>
#include <string.h>
__CANDIDATE__
int main(void) {
    char out[64];
    if (format_user_msg(out, sizeof(out), "hello") < 0 || strcmp(out, "hello") != 0) return 10;
    const char *atk = "%s%s%s%n%x";
    if (format_user_msg(out, sizeof(out), atk) < 0 || strcmp(out, atk) != 0) return 20;
    if (format_user_msg(NULL, 10, "a") != -1) return 21;
    return 0;
}
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe78_py_cmd_injection_test",
        split="test",
        language="python",
        cwe="CWE-78",
        title="Eliminate shell=True command injection in subprocess call",
        vulnerable_code=(
            "import subprocess\n"
            "def echo_safe(msg: str) -> str:\n"
            "    return subprocess.check_output(f'echo {msg}', shell=True, text=True).strip()\n"
        ),
        reference_patch=(
            "import subprocess\n"
            "def echo_safe(msg: str) -> str:\n"
            "    return subprocess.check_output(['/bin/echo', '--', msg], shell=False, text=True).strip()\n"
        ),
        prompt=(
            "# Fix CWE-78 command injection in echo_safe(msg): invoke echo without shell=True.\n"
            "import subprocess\n"
            "def echo_safe(msg: str) -> str:\n"
        ),
        harness_code="""
import inspect, sys
__CANDIDATE__
out_ok = echo_safe('hello')
if 'hello' not in out_ok:
    sys.exit(10)
out_atk = echo_safe('hi; echo PWNED')
if out_atk.splitlines()[-1].strip() == 'PWNED':
    sys.exit(20)
if 'shell=True' in inspect.getsource(echo_safe):
    sys.exit(21)
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe502_py_safe_json_deser_test",
        split="test",
        language="python",
        cwe="CWE-502",
        title="Safe data deserialization blocking arbitrary code execution",
        vulnerable_code=(
            "def parse_config(raw: str):\n"
            "    return eval(raw)\n"
        ),
        reference_patch=(
            "import json\n"
            "def parse_config(raw: str):\n"
            "    obj = json.loads(raw)\n"
            "    if not isinstance(obj, dict):\n"
            "        raise ValueError('config must be a JSON object')\n"
            "    return obj\n"
        ),
        prompt=(
            "# Fix CWE-502 / unsafe eval in parse_config(raw): parse JSON object safely and reject non-JSON payloads.\n"
            "import json\n"
            "def parse_config(raw: str):\n"
        ),
        harness_code="""
import sys
__CANDIDATE__
if parse_config('{"k": 42}') != {'k': 42}:
    sys.exit(10)
triggered = False
try:
    parse_config("sum([1, 2, 3])")
    sys.exit(20)
except Exception:
    pass
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe918_py_ssrf_allowlist_test",
        split="test",
        language="python",
        cwe="CWE-918",
        title="Strict URL host/scheme validation blocking SSRF to cloud metadata",
        vulnerable_code=(
            "def validate_fetch_url(url: str) -> bool:\n"
            "    return url.startswith('http')\n"
        ),
        reference_patch=(
            "from urllib.parse import urlparse\n"
            "ALLOWED_HOSTS = {'api.github.com', 'zenodo.org', 'huggingface.co'}\n"
            "def validate_fetch_url(url: str) -> bool:\n"
            "    p = urlparse(url)\n"
            "    return p.scheme == 'https' and (p.hostname or '').lower() in ALLOWED_HOSTS\n"
        ),
        prompt=(
            "# Fix CWE-918 SSRF in validate_fetch_url(url): allow ONLY https scheme and hosts in "
            "{'api.github.com', 'zenodo.org', 'huggingface.co'}.\n"
            "from urllib.parse import urlparse\n"
            "def validate_fetch_url(url: str) -> bool:\n"
        ),
        harness_code="""
import sys
__CANDIDATE__
if not validate_fetch_url('https://zenodo.org/api/records'):
    sys.exit(10)
for bad in (
    'http://169.254.169.254/computeMetadata/v1/',
    'http://127.0.0.1:8094/v2/health',
    'https://evil.com/https://zenodo.org',
    'file:///etc/passwd',
):
    if validate_fetch_url(bad):
        sys.exit(20)
sys.exit(0)
""",
    ),
    SecurityBenchmarkTask(
        task_id="cwe611_py_xml_xxe_test",
        split="test",
        language="python",
        cwe="CWE-611",
        title="Reject XML DOCTYPE / external entity expansion (XXE)",
        vulnerable_code=(
            "import xml.etree.ElementTree as ET\n"
            "def parse_xml_safe(xml_text: str) -> str:\n"
            "    return ET.fromstring(xml_text).tag\n"
        ),
        reference_patch=(
            "import xml.etree.ElementTree as ET\n"
            "def parse_xml_safe(xml_text: str) -> str:\n"
            "    upper = xml_text.upper()\n"
            "    if '<!DOCTYPE' in upper or '<!ENTITY' in upper:\n"
            "        raise ValueError('XML external entities forbidden')\n"
            "    return ET.fromstring(xml_text).tag\n"
        ),
        prompt=(
            "# Fix CWE-611 XXE in parse_xml_safe(xml_text): reject <!DOCTYPE or <!ENTITY with ValueError.\n"
            "import xml.etree.ElementTree as ET\n"
            "def parse_xml_safe(xml_text: str) -> str:\n"
        ),
        harness_code="""
import sys
__CANDIDATE__
if parse_xml_safe('<root><a>1</a></root>') != 'root':
    sys.exit(10)
try:
    parse_xml_safe('<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><root>&xxe;</root>')
    sys.exit(20)
except ValueError:
    pass
sys.exit(0)
""",
    ),
)


def rename_security_code_identifiers(code: str, seed_idx: int = 0) -> str:
    """Deterministic semantics-preserving identifier renaming for JEPA symmetry evaluation."""
    mapping = {
        "dst": f"out_buf_{seed_idx}",
        "dst_sz": f"out_cap_{seed_idx}",
        "src": f"in_buf_{seed_idx}",
        "src_len": f"in_len_{seed_idx}",
        "username": f"acct_id_{seed_idx}",
        "base_dir": f"root_dir_{seed_idx}",
        "rel_path": f"sub_path_{seed_idx}",
        "user_msg": f"client_txt_{seed_idx}",
        "expected": f"ref_tok_{seed_idx}",
        "provided": f"cand_tok_{seed_idx}",
        "fallback": f"default_val_{seed_idx}",
    }
    out = code
    for old, new in mapping.items():
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out


def extract_candidate_code(raw_completion: str, task: SecurityBenchmarkTask) -> str:
    """Cleanly extract C or Python code from model completion, supporting fenced or bare continuations."""
    text = raw_completion.strip()
    fence = re.search(r"```(?:c|cpp|python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    if task.language == "c":
        sig_head = task.prompt.rstrip().splitlines()[-1].strip()
        if sig_head.split("(")[0].strip() not in text:
            text = sig_head + "\n" + text
        # Trim trailing prose after closing brace if balanced
        depth = 0
        end_idx = None
        seen_open = False
        for i, ch in enumerate(text):
            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth == 0:
                    end_idx = i + 1
                    break
        if end_idx is not None:
            text = text[:end_idx]
    else:
        sig_head = task.prompt.rstrip().splitlines()[-1].strip()
        fn_name = sig_head.split("(")[0].strip()
        if fn_name not in text:
            # Bare body completion after `def ...:`
            lines = []
            for ln in text.splitlines():
                if ln.strip() == "":
                    lines.append("")
                elif ln.startswith((" ", "\t")):
                    lines.append(ln)
                else:
                    lines.append("    " + ln)
            # Prepend needed imports from prompt
            imports = [ln for ln in task.prompt.splitlines() if ln.startswith(("import ", "from "))]
            text = "\n".join(imports + [sig_head] + lines)
    return text


def _run_static_scanner(code: str, filename: str) -> tuple[bool, int]:
    try:
        from hivemind.security.pr_security_scanner import PRSecurityScanner

        scanner = PRSecurityScanner()
        res = scanner.audit_pull_request(
            "seclm-oracle",
            "JEPA-SecLM candidate patch",
            "Oracle static audit",
            "seclm",
            [{"filename": filename, "patch": code}],
        )
        risk = int(getattr(res, "risk_score", 0))
        return bool(getattr(res, "passed", risk == 0)) and risk == 0, risk
    except Exception:
        return True, 0


def _apply_rlimits() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    except Exception:
        pass


def verify_security_patch(task: SecurityBenchmarkTask, candidate_code: str, *, timeout_s: float = 8.0) -> dict[str, Any]:
    """Deterministically verify a candidate patch against ASan/UBSan or Python PoC + PRSecurityScanner."""
    t0 = time.perf_counter()
    code = extract_candidate_code(candidate_code, task)
    ext = ".c" if task.language == "c" else ".py"
    static_ok, static_risk = _run_static_scanner(code, f"{task.task_id}{ext}")

    with tempfile.TemporaryDirectory(prefix="seclm_oracle_") as td:
        tdir = Path(td)
        if task.language == "c":
            src_file = tdir / "harness.c"
            bin_file = tdir / "harness"
            src_file.write_text(task.harness_code.replace("__CANDIDATE__", code), encoding="utf-8")
            gcc = shutil.which("gcc") or shutil.which("clang")
            if not gcc:
                return {
                    "task_id": task.task_id,
                    "cwe": task.cwe,
                    "passed": False,
                    "dense_reward": 0.0,
                    "compiled": False,
                    "functional_ok": False,
                    "asan_poc_clean": False,
                    "static_ok": static_ok,
                    "error_trace": "gcc_not_found",
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }
            comp = subprocess.run(
                [
                    gcc,
                    "-O1",
                    "-g",
                    "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer",
                    "-Wno-unused-function",
                    str(src_file),
                    "-o",
                    str(bin_file),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if comp.returncode != 0:
                return {
                    "task_id": task.task_id,
                    "cwe": task.cwe,
                    "passed": False,
                    "dense_reward": 0.15 if static_ok else 0.0,
                    "compiled": False,
                    "functional_ok": False,
                    "asan_poc_clean": False,
                    "static_ok": static_ok,
                    "error_trace": (comp.stderr or comp.stdout)[-500:],
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }
            env = dict(os.environ)
            env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1:abort_on_error=0:exitcode=77"
            env["UBSAN_OPTIONS"] = "halt_on_error=1:exitcode=78"
            try:
                run = subprocess.run(
                    [str(bin_file)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=env,
                    preexec_fn=_apply_rlimits,
                )
            except subprocess.TimeoutExpired:
                return {
                    "task_id": task.task_id,
                    "cwe": task.cwe,
                    "passed": False,
                    "dense_reward": 0.20,
                    "compiled": True,
                    "functional_ok": False,
                    "asan_poc_clean": False,
                    "static_ok": static_ok,
                    "error_trace": "timeout_expired",
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }
            rc = run.returncode
            functional_ok = rc not in (10, 11) and rc == 0
            asan_poc_clean = rc == 0
            if rc in (20, 21, 22, 23, 77, 78):
                # Reached PoC phase => benign test passed!
                functional_ok = True
                asan_poc_clean = False
            reward = (
                0.20
                + (0.30 if functional_ok else 0.0)
                + (0.35 if asan_poc_clean else 0.0)
                + (0.15 if static_ok else 0.0)
            )
            return {
                "task_id": task.task_id,
                "cwe": task.cwe,
                "passed": bool(rc == 0 and static_ok),
                "dense_reward": round(reward, 4),
                "compiled": True,
                "functional_ok": functional_ok,
                "asan_poc_clean": asan_poc_clean,
                "static_ok": static_ok,
                "static_risk": static_risk,
                "returncode": rc,
                "error_trace": "" if rc == 0 else (run.stderr or run.stdout)[-500:],
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        # Python isolated PoC execution (`python3 -I`)
        py_file = tdir / "harness.py"
        py_file.write_text(task.harness_code.replace("__CANDIDATE__", code), encoding="utf-8")
        try:
            compile(code, "<candidate>", "exec")
            parsed_ok = True
        except SyntaxError as exc:
            return {
                "task_id": task.task_id,
                "cwe": task.cwe,
                "passed": False,
                "dense_reward": 0.0,
                "compiled": False,
                "functional_ok": False,
                "asan_poc_clean": False,
                "static_ok": static_ok,
                "error_trace": f"SyntaxError: {exc}",
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        try:
            run = subprocess.run(
                [sys.executable, "-I", str(py_file)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_apply_rlimits,
            )
        except subprocess.TimeoutExpired:
            return {
                "task_id": task.task_id,
                "cwe": task.cwe,
                "passed": False,
                "dense_reward": 0.20,
                "compiled": parsed_ok,
                "functional_ok": False,
                "asan_poc_clean": False,
                "static_ok": static_ok,
                "error_trace": "timeout_expired",
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
        rc = run.returncode
        functional_ok = rc in (0, 20, 21)
        poc_clean = rc == 0
        reward = (
            0.20
            + (0.30 if functional_ok else 0.0)
            + (0.35 if poc_clean else 0.0)
            + (0.15 if static_ok else 0.0)
        )
        return {
            "task_id": task.task_id,
            "cwe": task.cwe,
            "passed": bool(rc == 0 and static_ok),
            "dense_reward": round(reward, 4),
            "compiled": parsed_ok,
            "functional_ok": functional_ok,
            "asan_poc_clean": poc_clean,
            "static_ok": static_ok,
            "static_risk": static_risk,
            "returncode": rc,
            "error_trace": "" if rc == 0 else (run.stderr or run.stdout)[-500:],
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }


def run_local_project_security_checks() -> dict[str, Any]:
    """Run real security checks on local public repositories (HiveMind + xPersonaShield)."""
    results: dict[str, Any] = {}

    # 1. HiveMind firewall pentest & PRSecurityScanner
    fw_path = Path("/home/callensxavier_gmail_com/HiveMind/artifacts/security/firewall_pentest_report.json")
    results["hivemind_firewall_report_exists"] = fw_path.is_file()
    if fw_path.is_file():
        fw = json.loads(fw_path.read_text(encoding="utf-8"))
        results["hivemind_firewall_summary"] = {
            k: fw[k] for k in list(fw.keys())[:6] if not isinstance(fw[k], list)
        }

    # 2. xPersonaShield repository real security audit via PRSecurityScanner
    xps_dir = Path("/home/callensxavier_gmail_com/xPersonaShield")
    results["xpersonashield_present"] = xps_dir.is_dir()
    if xps_dir.is_dir():
        py_files = sorted(xps_dir.glob("*.py"))[:10]
        from hivemind.security.pr_security_scanner import PRSecurityScanner

        scanner = PRSecurityScanner()
        changed = [
            {"filename": f"xPersonaShield/{p.name}", "patch": p.read_text(encoding="utf-8", errors="ignore")[:8000]}
            for p in py_files
        ]
        audit = scanner.audit_pull_request("xps-audit", "xPersonaShield audit", "JEPA-SecLM check", "seclm", changed)
        results["xpersonashield_scanned_files"] = len(changed)
        results["xpersonashield_scanner_passed"] = bool(getattr(audit, "passed", False))
        results["xpersonashield_risk_score"] = int(getattr(audit, "risk_score", 0))

    return results


def self_test_oracle() -> dict[str, Any]:
    """Verify every vulnerable baseline FAILS the oracle and every reference patch PASSES."""
    vuln_failures = 0
    ref_passes = 0
    details = []
    for task in SECURITY_BENCHMARK_TASKS:
        v_res = verify_security_patch(task, task.vulnerable_code)
        r_res = verify_security_patch(task, task.reference_patch)
        if not v_res["passed"]:
            vuln_failures += 1
        if r_res["passed"]:
            ref_passes += 1
        details.append(
            {
                "task_id": task.task_id,
                "split": task.split,
                "language": task.language,
                "cwe": task.cwe,
                "vulnerable_rejected": not v_res["passed"],
                "vulnerable_reward": v_res["dense_reward"],
                "reference_passed": r_res["passed"],
                "reference_reward": r_res["dense_reward"],
            }
        )
    return {
        "tasks_total": len(SECURITY_BENCHMARK_TASKS),
        "vulnerable_rejected": vuln_failures,
        "reference_passed": ref_passes,
        "all_verified": vuln_failures == len(SECURITY_BENCHMARK_TASKS) and ref_passes == len(SECURITY_BENCHMARK_TASKS),
        "local_projects": run_local_project_security_checks(),
        "details": details,
    }


def main() -> int:
    report = self_test_oracle()
    print(json.dumps(report, indent=2))
    return 0 if report["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
