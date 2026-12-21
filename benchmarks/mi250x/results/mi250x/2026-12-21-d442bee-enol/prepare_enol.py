"""Prepare the seed-42 enol subset from Dataverse file 14494540.
Usage: python prepare_enol.py replication.zip NEW_DIRECTORY
"""
import argparse, hashlib, json, shutil, zipfile
from pathlib import Path
import numpy as np

def digest(path, alg="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f,alg).hexdigest()

def prepare(archive, out):
    md5 = digest(archive,"md5")
    if md5 != "15f03186e39108dfb3643f4afb891f46":
        raise ValueError("Wrong archive MD5")
    out.mkdir(parents=True,exist_ok=False,mode=0o700)
    root=out/"source"
    with zipfile.ZipFile(archive) as z:
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in z.namelist()):
            raise ValueError("Unsafe archive path")
        z.extractall(root)
    hashes={}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        sha,fn=line.split(maxsplit=1)
        fn=Path(fn.lstrip("*"))
        if fn.is_absolute() or ".." in fn.parts or digest(root/fn)!=sha:
            raise ValueError(f"Bad archive member {fn}")
        hashes[str(fn)]=sha
    assert len(hashes)==44 and set(hashes)=={str(x.relative_to(root)) for x in root.rglob("*.npy")}
    orig=root/"enol/balf"
    pool=out/"data/enol/balf"
    pool.mkdir(parents=True)
    gaps=np.abs(np.load(orig/"acn_GAP12.npy",allow_pickle=False)).reshape(-1)
    assert np.isfinite(gaps).all()
    edges=np.quantile(gaps,np.linspace(0.,1.,21))
    bins=np.digitize(gaps,edges[1:-1],right=False)
    rng=np.random.default_rng(42)
    indices=np.concatenate([rng.choice(np.flatnonzero(bins==i),100,replace=False) for i in range(20)])
    assert len(np.unique(indices))==2000 and np.all(np.bincount(bins[indices])==100)
    np.save(out/"indices.npy",indices)
    meta=dict(doi="10.7910/DVN/HCL8EK",file_id=14494540,url="https://dataverse.harvard.edu/api/access/datafile/14494540",
              archive_md5=md5,archive_sha256=digest(archive),verified_members=len(hashes),numpy=np.__version__,seed=42,
              pool_rows=len(gaps),subset_rows=len(indices),indices_sha256=digest(out/"indices.npy"),index_base=0,
              algorithm="default_rng(42), choice without replacement in ascending absolute reference GAP12 bins, 100 per bin",
              quantiles=edges.tolist(),populations=np.bincount(bins).tolist(),arrays={},ics={})
    for f in sorted(orig.glob("*.npy")):
        x=np.load(f,mmap_mode="r",allow_pickle=False)
        assert x.shape[0]==len(gaps)
        sub=x[indices]
        assert np.isfinite(sub).all()
        dest=pool/f.name
        np.save(dest,sub,allow_pickle=False)
        y=np.load(dest,allow_pickle=False)
        assert x.dtype==y.dtype and np.array_equal(y,x[indices])
        meta["arrays"][f.name]=dict(sha256=digest(dest),source_sha256=digest(f),dtype=str(x.dtype),shape=list(y.shape))
    assert len(meta["arrays"])==19
    expected=[8,8,6,6,6,6,6,1,1,1,1,1,1,1,1]
    assert np.all(np.load(pool/"acn_Z.npy")==expected)
    ics=out/"ics"
    shutil.copytree(root/"enol/ics",ics)
    for f in sorted(ics.glob("*.npy")):
        x=np.load(f,allow_pickle=False)
        assert np.isfinite(x).all()
        if f.stem.endswith("_Z"):assert np.all(x==expected)
        else:assert x.shape[1:]==(15,3) and len(x)>=16
        meta["ics"][f.name]=dict(sha256=digest(f),shape=list(x.shape),dtype=str(x.dtype))
    ic=np.load(ics/"enol1ps_R0.npy")
    assert ic.shape==np.load(ics/"enol1ps_V0.npy").shape
    coords={r.astype('float64').tobytes() for r in np.load(pool/"acn_R.npy")}
    meta["exact_ic_training_overlaps"]=sum(r.astype('float64').tobytes() in coords for r in ic)
    (out/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(f"Verified {len(hashes)} arrays. Selected 2000 of {len(gaps)} frames, {len(ic)} separate initial conditions, {meta['exact_ic_training_overlaps']} exact coordinate overlaps.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    prepare(args.archive,args.out)
