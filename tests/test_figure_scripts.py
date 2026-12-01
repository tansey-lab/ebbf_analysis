"""Static checks on the figure scripts (they need the paper's data to run)."""
import ast
import glob
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..", "scripts", "figures")
SCRIPTS = sorted(glob.glob(f"{ROOT}/*/*.py"))


def test_all_scripts_present():
    assert len(SCRIPTS) == 19


@pytest.mark.parametrize("path", SCRIPTS, ids=os.path.basename)
def test_script_is_clean(path):
    with open(path) as fh:
        code = fh.read()
    stripped = ast.unparse(ast.parse(code))        # code only: the markdown cells are comments
    for pat in (r"\bndiff\b", r"/data1", r"\.savefig\(", r"\.png\b", r"['\"]figures/",
                r"[!=]=\s*['\"]original['\"]", r"\bebbf_version\b", r"EBBF_ANALYSIS_", r"\bplt\.show\(", r"\bdisplay\("):
        assert not re.search(pat, stripped), (pat, os.path.basename(path))
    first_code_cell = re.split(r"^# %%$", code, flags=re.M)[1]
    assert "configure(" in first_code_cell


def test_runner_lists_every_script():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "run_all.py"), "--list"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert len(out) == len(SCRIPTS) and "figure_3/denovo_umap_linghua" in out
