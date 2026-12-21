"""Export pinned test trees from a full fork clone using a temporary Git index."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

upstream = "8edb99ad204ca77da11b9f601db7b7e19b022c18"
base = "128103ca89304468d1874f81a307b63776314134"
pr2 = "44e878f8dd6e5845f71e036bfeed066c4e4ba25e"
pr3 = "6a11238fd2083fa8b2d1d19b45d3c8a66d3905ad"
pr4 = "fb44bd352820f574e1c19e6254e64af708e5e3a6"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path, help="full clone containing all pinned commits")
parser.add_argument("target", type=Path, help="new directory for the benchmark trees")
args = parser.parse_args()
repo, target = args.repo.resolve(), args.target.resolve()
env = os.environ.copy()


def git(*args, data=None):
    return subprocess.check_output(["git", "-C", str(repo), *args], input=data, env=env)


for sha in (upstream, base, pr2, pr3, pr4):
    try:
        git("cat-file", "-e", sha + "^{commit}")
    except subprocess.CalledProcessError:
        parser.error(f"Missing commit {sha}. Fetch all branches from the fork with full history.")
assert git("rev-parse", pr3 + "^").decode().strip() == upstream
assert len(git("diff", "--name-only", upstream, pr3).splitlines()) == 4
target.mkdir(parents=True, exist_ok=False)
with tempfile.TemporaryDirectory() as tmp:
    env["GIT_INDEX_FILE"] = str(Path(tmp) / "index")
    for label, start, patches in [
        ("pr2", pr2, []), ("pr3", pr3, []), ("pr4", pr4, []),
        ("base3", base, [(upstream, pr3)]),
        ("kernel3", pr2, [(upstream, pr3)]),
        ("species3", pr4, [(upstream, pr3)]),
        ("both3", pr2, [(base, pr4), (upstream, pr3)]),
    ]:
        git("read-tree", start)
        for parent, tip in patches:
            patch = git("diff", "--binary", parent, tip)
            git("apply", "--cached", "--3way", "-", data=patch)
        assert not git("ls-files", "-u")
        print(label, git("write-tree").decode().strip())
        git("checkout-index", "--all", "--prefix=" + str(target / label) + "/")
