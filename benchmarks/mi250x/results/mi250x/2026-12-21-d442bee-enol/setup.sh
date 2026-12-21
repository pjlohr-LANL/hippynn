#!/usr/bin/env bash
# Run from a fresh private workspace with the replication archive and Python environment available.
set -euo pipefail
umask 077
scripts=$(cd "$(dirname "$0")" && pwd)
if [ ! -d hippynn-bench ]; then
    git clone --branch benchmarks/mi250x --no-single-branch https://github.com/pjlohr-LANL/hippynn.git hippynn-bench
    git -C hippynn-bench switch --detach d442bee1d005bb31845597d37d8140d781ced0c0
fi
test "$(git -C hippynn-bench rev-parse HEAD)" = d442bee1d005bb31845597d37d8140d781ced0c0
if [ ! -d pyseqm ]; then
    git init -q pyseqm
    git -C pyseqm fetch --depth=1 https://github.com/lanl/PYSEQM.git e273f6d6f72bb2ced3f0e1a8491b39d09f4d2b5c
    git -C pyseqm checkout --detach FETCH_HEAD
fi
test "$(git -C pyseqm rev-parse HEAD)" = e273f6d6f72bb2ced3f0e1a8491b39d09f4d2b5c
if [ ! -f replication.zip ]; then
    curl -fsSL --retry 3 https://dataverse.harvard.edu/api/access/datafile/14494540 -o replication.zip
fi
python "$scripts/prepare_enol.py" replication.zip prepared
(cd prepared/source && sha256sum --quiet -c SHA256SUMS)
mkdir training
git -C hippynn-bench archive 25ca5855abbbc748ba4edaa074db21c7618a8cd7 examples/ml_namd | tar -x -C training
git -C hippynn-bench archive 8edb99ad204ca77da11b9f601db7b7e19b022c18 hippynn | tar -x -C training
source "$scripts/paths.sh"
cp -r prepared/data/enol "$ML_NAMD_DATA_ROOT/"
cp prepared/ics/*.npy "$ICS/"
sed -i -E 's/("max_epochs":[ ]*)"300"/\1"20"/' training/examples/ml_namd/scripts/training/tools/config_gen.py
echo "d88a82468122a68085fbdb35af7b040ca4b1d4364ee3524980f5c4ebd45d0e7e  training/examples/ml_namd/scripts/training/tools/config_gen.py" | sha256sum --quiet -c -
cp "$scripts"/{paths.sh,run_pair.sh,verify_pair.py,metrics.py} .
python -m pip install --only-binary=:all: --no-deps --target deps psutil==7.2.2 pandas==2.3.3 pytz==2026.6
