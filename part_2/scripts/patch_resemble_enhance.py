"""Idempotent one-line NumPy-2 compatibility patch for resemble-enhance 0.0.1 (float() on a 1-element fsolve result)."""
import importlib.util, pathlib
spec = importlib.util.find_spec("resemble_enhance")
f = pathlib.Path(spec.origin).parent / "enhancer/lcfm/cfm.py"
s = f.read_text()
old = "a = float(scipy.optimize.fsolve(lambda a: h(1 / n, a) - 0.5, x0=0))"
new = "a = float(np.asarray(scipy.optimize.fsolve(lambda a: h(1 / n, a) - 0.5, x0=0)).ravel()[0])"
if old in s:
    f.write_text(s.replace(old, new)); print("patched", f)
else:
    print("already patched" if new in s else "pattern not found (different version?)")
