"""Remove one optimization group at a time from the validated PR-derived core."""

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("no_flags", "stages3", "no_qresident", "no_flags_no_qresident")


def source(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    text = (HERE / "optimized_core.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    forward = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "flash_attention_fwd"
    )
    if kind in ("no_flags", "no_flags_no_qresident"):
        count = 0
        for node in ast.walk(forward):
            if isinstance(node, ast.Call):
                removed = [k for k in node.keywords if k.arg == "unit_flag_ctrl"]
                count += len(removed)
                node.keywords = [k for k in node.keywords if k.arg != "unit_flag_ctrl"]
        if count != 4:
            raise RuntimeError("Unexpected GEMM/Fixpipe sites")
    if kind == "stages3":
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "num_stages"
            ):
                node.value = ast.Constant(3)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "annotate_buffer_versions"
            ):
                for key, value in zip(node.args[0].keys, node.args[0].values):
                    if isinstance(key, ast.Name) and key.id in ("K_shared", "V_shared", "S_ub"):
                        value.value = 3
    if kind in ("no_qresident", "no_flags_no_qresident"):
        qk = next(n for n in forward.body if isinstance(n, ast.FunctionDef) and n.name == "qk")
        kv_auto = next(
            n for n in forward.body if isinstance(n, ast.FunctionDef) and n.name == "kv_auto"
        )
        qk.args.args.insert(2, ast.arg(arg="Q_shared"))
        kv_auto.args.args.insert(3, ast.arg(arg="Q_shared"))
        for node in ast.walk(forward):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "qk":
                    node.args.insert(2, ast.Name(id="Q_shared", ctx=ast.Load()))
                elif node.func.id == "kv_step":
                    node.args.insert(3, ast.Name(id="Q_shared", ctx=ast.Load()))
        preload = ast.parse("T.copy(Q_shared[0:BR, 0:D], qk_b_l0)").body[0]
        for main in [
            n
            for n in ast.walk(forward)
            if isinstance(n, ast.FunctionDef) and n.name in ("main", "main_with_lse", "main_partial")
        ]:
            loop = next(
                n
                for n in ast.walk(main)
                if isinstance(n, ast.For)
                and isinstance(n.iter, ast.Call)
                and isinstance(n.iter.func, ast.Attribute)
                and n.iter.func.attr == "serial"
            )
            matching = [
                n
                for n in ast.walk(loop)
                if ast.dump(n, include_attributes=False)
                == ast.dump(preload, include_attributes=False)
            ]
            if len(matching) != 1:
                raise RuntimeError("Unexpected resident Q load")
            for parent in ast.walk(loop):
                for _, value in ast.iter_fields(parent):
                    if isinstance(value, list) and matching[0] in value:
                        value.remove(matching[0])
        qk.body.insert(0, preload)
    text = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    # Identify each ablation in captured work plans without changing scheduling.
    text = text.replace("policy='dn_nz_unified'", "policy='ablate_" + kind + "'")
    ast.parse(text)
    return text


def load(kind, output_dir):
    text = source(kind)
    output = Path(output_dir) / ("ablate_" + kind)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "operator.py"
    path.write_text(text, encoding="utf-8")
    name = "q4_ablate_" + hashlib.sha256(text.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, output


def build_candidates(q_len, kv_len, output_dir, kinds=None):
    functions = {}
    for kind in (KINDS if kinds is None else kinds):
        module, output = load(kind, output_dir)
        functions["ablate_" + kind] = module.build_candidates(q_len, kv_len, output)["dn_unified"]
    return functions


def preflight(output_dir, kinds=None):
    for kind in (KINDS if kinds is None else kinds):
        module, output = load(kind, output_dir)
        module.preflight(output / "preflight")
