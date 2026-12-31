from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RepositorySmoke(unittest.TestCase):
    def test_entrypoint(self):
        import ast

        path = ROOT / "app.py"
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        compile(tree, str(path), "exec")
        names = {getattr(item, "name", None) for item in tree.body}
        names.update(item.id for item in ast.walk(tree) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store))
        self.assertIn("wilson_ci", names)

        # Isolate the pure calculation from model loading or bot startup.
        import math
        function = next(item for item in tree.body if getattr(item, "name", None) == "wilson_ci")
        scope = {"np": math}
        exec(compile(ast.Module([function], []), str(path), "exec"), scope)
        calculate = scope["wilson_ci"]
        low, high = calculate(5, 10)
        self.assertAlmostEqual(low, 0.23659, places=4)
        self.assertAlmostEqual(high, 1 - low)

    def test_python_sources_compile(self):
        for relative in (
            'app.py',
            'test.py',
        ):
            with self.subTest(path=relative):
                compile((ROOT / relative).read_bytes(), relative, "exec")


if __name__ == "__main__":
    unittest.main()
