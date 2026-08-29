"""The seam is only real if it is enforced. This walks the import graph."""

import ast
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FORBIDDEN_IN_ENGINE = ("adapters", "simulation", "simulator", "generator")


def _module_imports(path):
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)

    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            # Reconstruct the dotted path including relative-import dots.
            names.append("." * (node.level or 0) + (node.module or ""))
            names.extend(a.name for a in node.names)
    return names


def _py_files(*parts):
    directory = os.path.join(ROOT, *parts)
    for dirpath, _, filenames in os.walk(directory):
        for fn in filenames:
            if fn.endswith(".py"):
                yield os.path.join(dirpath, fn)


class LayeringTests(unittest.TestCase):
    def test_engine_never_imports_an_adapter_or_the_simulator(self):
        offenders = []
        for path in _py_files("src", "engine"):
            for imported in _module_imports(path):
                if any(bad in imported for bad in FORBIDDEN_IN_ENGINE):
                    offenders.append(f"{os.path.relpath(path, ROOT)} -> {imported}")
        self.assertEqual(
            offenders, [],
            "engine code must depend only on ports/config/models:\n  " + "\n  ".join(offenders),
        )

    def test_ports_import_nothing_from_the_rest_of_the_app(self):
        offenders = []
        for path in _py_files("src", "ports"):
            for imported in _module_imports(path):
                if any(bad in imported for bad in FORBIDDEN_IN_ENGINE + ("engine",)):
                    offenders.append(f"{os.path.relpath(path, ROOT)} -> {imported}")
        self.assertEqual(offenders, [], "ports must be dependency-free contracts")

    def test_adapters_never_import_the_engine(self):
        """The seam cuts both ways.

        An adapter reaching into `src/engine/` is the same violation as the
        reverse, just pointing the other direction: it would mean swapping a
        processor could drag policy code along with it. The Razorpay channel
        needs a quiet-hours reading and derives it from `config.QUIET_HOURS`
        rather than importing `engine.constraints`, which is why this holds.
        """
        offenders = []
        for path in _py_files("src", "adapters"):
            for imported in _module_imports(path):
                if "engine" in imported:
                    offenders.append(f"{os.path.relpath(path, ROOT)} -> {imported}")
        self.assertEqual(
            offenders, [],
            "adapters must depend only on ports/config:\n  " + "\n  ".join(offenders),
        )

    def test_only_the_composition_root_wires_adapters_to_the_engine(self):
        """Exactly one module is allowed to know both sides exist."""
        wiring = []
        for path in _py_files("src"):
            rel = os.path.relpath(path, ROOT)
            if rel.startswith(os.path.join("src", "adapters")):
                continue
            imports = _module_imports(path)
            touches_adapters = any("adapters" in i for i in imports)
            touches_engine = any("engine" in i for i in imports)
            if touches_adapters and touches_engine:
                wiring.append(rel)
        self.assertEqual(wiring, [os.path.join("src", "runner.py")])


if __name__ == "__main__":
    unittest.main()
