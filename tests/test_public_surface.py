from __future__ import annotations

import ast
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRIVATE_MODULES = {"prior", "paper", "config", "model", "benchmarks", "utils", "cli", "visualize", "preprocessing", "ask", "runs"}

PRIVATE_PATHS = ("prior/", "paper/", "runs/", "release/", "model/", "utils/", "cli/", "visualize/", "preprocessing/", "tests/synthetic/", "tools/", "config.py", "config.toml", "ask.py", ".env")


def public_sources() -> list[Path]:
    files = [path for folder in ("dokernel", "tests", "examples") for path in sorted((ROOT / folder).rglob("*.py"))]
    return [path for path in files if "synthetic" not in path.relative_to(ROOT).parts]


def imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


class PublicSurfaceTests(unittest.TestCase):
    def test_nothing_imports_a_private_module(self):
        sources = public_sources()
        self.assertGreater(len(sources), 10)
        for path in sources:
            with self.subTest(file=str(path.relative_to(ROOT))):
                self.assertEqual(imported_modules(path) & PRIVATE_MODULES, set())

    def test_the_package_imports_only_its_declared_dependencies(self):
        allowed = {"dokernel", "torch", "numpy", "pandas", "pydantic", "safetensors", "huggingface_hub"}
        optional = {"dokernel/plot.py": {"matplotlib"}}
        import sys

        standard = set(sys.stdlib_module_names)
        for path in sorted((ROOT / "dokernel").rglob("*.py")):
            name = path.relative_to(ROOT).as_posix()
            with self.subTest(file=name):
                self.assertEqual(imported_modules(path) - standard - allowed - optional.get(name, set()), set())

    def test_an_optional_dependency_is_imported_only_when_it_is_used(self):
        tree = ast.parse((ROOT / "dokernel" / "plot.py").read_text())
        at_the_top = {alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
        at_the_top |= {node.module.split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom) and node.module}
        self.assertNotIn("matplotlib", at_the_top)

    def test_the_benchmarks_import_nothing_private(self):
        sources = sorted((ROOT / "benchmarks").rglob("*.py"))
        if not sources:
            self.skipTest("no benchmarks in this checkout")
        private = PRIVATE_MODULES - {"benchmarks"}
        for path in sources:
            with self.subTest(file=str(path.relative_to(ROOT))):
                self.assertEqual(imported_modules(path) & private, set())

    def test_no_private_path_is_tracked_by_git(self):
        try:
            listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("not a git checkout")
        tracked = [name for name in listed if name.startswith(PRIVATE_PATHS)]
        self.assertEqual(tracked, [], "these paths must not be published")
        downloaded = [name for name in listed if name.startswith("benchmarks/") and {"data", "results"} & set(name.split("/")[:-1])]
        self.assertEqual(downloaded, [], "a benchmark's downloads and results must not be published")


if __name__ == "__main__":
    unittest.main()
