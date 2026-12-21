import subprocess
import sys

CODE = "from collide2v import core, _interleave; print(core.DATA_ROOT, _interleave.READ_BYTES)"


def _run(env: dict[str, str]) -> list[str]:
    out = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


def test_environment_sets_the_data_root_and_the_read_size(monkeypatch) -> None:
    monkeypatch.delenv("COLLIDE2V_DATA_ROOT", raising=False)
    monkeypatch.delenv("COLLIDE2V_READ_BYTES", raising=False)
    import os

    root, size = _run(dict(os.environ))
    assert root.startswith("/eos/") and size == str(2**30)
    env = dict(os.environ, COLLIDE2V_DATA_ROOT="/data/copy", COLLIDE2V_READ_BYTES="12345")
    assert _run(env) == ["/data/copy", "12345"]
