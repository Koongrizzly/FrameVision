"""Prepare private UTF-8-compatible runtime copies; keep verified originals intact."""
import ast
import hashlib
import os
from pathlib import Path
import shutil


_ONNX_COMPAT = """
def _fv_ort_run(session, outputs, feeds, *args, **kwargs):
    import numpy as np
    types = {item.name: item.type for item in session.get_inputs()}
    feeds = dict(feeds)
    for key, value in feeds.items():
        expected = types.get(key)
        if expected in ('tensor(int64)', 'tensor(int32)'):
            feeds[key] = np.asarray(value, dtype=np.int64 if expected == 'tensor(int64)' else np.int32)
    return session.run(outputs, feeds, *args, **kwargs)
"""

class _Utf8(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ''
        if name == 'run' and isinstance(fn, ast.Attribute) and len(node.args) >= 2 and isinstance(node.args[1], ast.Dict):
            return ast.copy_location(ast.Call(func=ast.Name(id='_fv_ort_run', ctx=ast.Load()), args=[fn.value, *node.args], keywords=node.keywords), node)
        if any(k.arg in ('encoding', None) for k in node.keywords) or any(isinstance(a, ast.Starred) for a in node.args):
            return node
        if name == 'read_text' and not node.args:
            node.keywords.append(ast.keyword(arg='encoding', value=ast.Constant('utf-8')))
        elif name == 'open':
            owner = fn.value if isinstance(fn, ast.Attribute) else None
            owner_name = owner.id if isinstance(owner, ast.Name) else ''
            # Builtin/io/gzip take filename first; Path.open takes mode first.
            filename_first = isinstance(fn, ast.Name) or owner_name in ('gzip', 'io', 'builtins', 'bz2', 'lzma')
            mode_index = 1 if filename_first else 0
            mode = next((k.value for k in node.keywords if k.arg == 'mode'), None)
            if mode is None and len(node.args) > mode_index:
                mode = node.args[mode_index]
            compressed = owner_name in ('gzip', 'bz2', 'lzma')
            default_text = not compressed and (filename_first or isinstance(owner, (ast.Name, ast.Call, ast.BinOp, ast.Attribute)))
            text = (isinstance(mode, ast.Constant) and isinstance(mode.value, str) and 'b' not in mode.value and ('t' in mode.value or (not compressed and mode.value in ('r', 'w', 'a', 'x', 'r+','w+','a+','x+')))) or (mode is None and default_text)
            # Avoid altering unrelated .open APIs unless explicit text mode or a Path-like call.
            if not filename_first and mode is None:
                text = False
            enc_index = 3 if filename_first else 2
            if text and len(node.args) <= enc_index:
                node.keywords.append(ast.keyword(arg='encoding', value=ast.Constant('utf-8')))
        elif name == 'TextIOWrapper' and len(node.args) < 2:
            node.keywords.append(ast.keyword(arg='encoding', value=ast.Constant('utf-8')))
        return node


def prepare_runtime(folder):
    folder = Path(folder).resolve()
    runtime = folder / '_fv_utf8_runtime_v1'
    runtime.mkdir(exist_ok=True)
    sources = ('onnx_tts.py', 'nano_frontend.py')
    for name in sources:
        src = folder / name
        tree = ast.parse(src.read_text(encoding='utf-8'), filename=str(src))
        tree = ast.fix_missing_locations(_Utf8().visit(tree))
        content = ast.unparse(tree) + '\n'
        if '_fv_ort_run(' in content:
            content += _ONNX_COMPAT
        compile(content, str(src), 'exec')
        dst = runtime / name
        if not dst.exists() or dst.read_text(encoding='utf-8') != content:
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(content, encoding='utf-8')
            os.replace(tmp, dst)
    # Mirror only known runtime assets. No changes to the downloaded originals.
    assets = [folder / 'config.json', folder / 'voices.safetensors']
    for sub in ('frontend', 'onnx'):
        assets.extend(p for p in (folder / sub).rglob('*') if p.is_file() and not p.name.endswith(('.part', '.aria2')))
    for src in assets:
        dst = runtime / src.relative_to(folder)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            try:
                if os.path.samefile(src, dst):
                    continue
            except OSError:
                pass
        tmp = dst.with_name(dst.name + '.tmp')
        tmp.unlink(missing_ok=True)
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    return runtime
