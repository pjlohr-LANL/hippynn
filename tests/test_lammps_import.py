"""
Importing hippynn with a LAMMPS python package that can't load its ML-IAP coupling.
"""
import subprocess
import sys

# A stand-in lammps package whose mliap subpackage fails the way LAMMPS's does when it can't find libpython.
BROKEN_LAMMPS = """
import importlib.abc, sys, types

class BrokenMLIAP(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "lammps.mliap":
            raise OSError("Unable to locate python shared library")

lammps = types.ModuleType("lammps")
lammps.__path__ = []
sys.modules["lammps"] = lammps
sys.meta_path.insert(0, BrokenMLIAP())
import hippynn
print("imported")
"""


def test_hippynn_imports_when_lammps_mliap_cannot_load():
    result = subprocess.run([sys.executable, "-c", BROKEN_LAMMPS], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert "imported" in result.stdout
