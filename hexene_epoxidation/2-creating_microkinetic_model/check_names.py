"""Static scan for unbound names and use-before-assignment inside functions."""
import argparse
import ast
import builtins
import io


def module_scope(tree):
    names = set(dir(builtins))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split('.')[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, ast.If) and getattr(node, 'typ', None) == 'import':
            pass
    return names


def scan(path):
    tree = ast.parse(io.open(path, encoding='utf-8').read())
    tops = module_scope(tree)
    problems = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        params |= {a.arg for f2 in ast.walk(fn)
                   if isinstance(f2, ast.Lambda) for a in f2.args.args}
        bound = set(params)
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node, ast.comprehension):
                bound.update(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name))
            elif isinstance(node, ast.ExceptHandler) and node.name:
                bound.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                bound.update((a.asname or a.name).split('.')[0] for a in node.names)
        loads, stores = {}, {}
        for node in ast.walk(fn):
            if not isinstance(node, ast.Name):
                continue
            if node.id in bound:
                (stores if isinstance(node.ctx, ast.Store) else loads).setdefault(
                    node.id, []).append(node.lineno)
            elif isinstance(node.ctx, ast.Load) and node.id not in tops:
                problems.append("{}:{}: {} 在 {} 内未绑定 (NameError)".format(
                    path, node.lineno, node.id, fn.name))
        for name, lines in loads.items():
            if name in params or name not in stores:
                continue                    # 参数与闭包外来的只作记录
            if min(stores[name]) > min(lines):
                problems.append("{}:{}: {} 先用后赋 (UnboundLocalError)，store 在 L{}".format(
                    path, min(lines), name, min(stores[name])))
    return problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=["mkm_job.py"])
    found = []
    for target in ap.parse_args().files:
        found += scan(target)
    print("\n".join(sorted(set(found))) or "clean")
