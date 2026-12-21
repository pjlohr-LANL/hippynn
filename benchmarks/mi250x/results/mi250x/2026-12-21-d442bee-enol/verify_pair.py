from pathlib import Path
import json, hashlib, os, sys
import numpy as np
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
a,b,pool,gen=[Path(os.environ[x]) for x in ('MODEL_A','MODEL_B','POOL','GENA')]
stamp=json.loads((gen/'genA_source.json').read_text())
assert stamp['best_model_sha256']==sha(a/'best_model.pt') and Path(stamp['modelA_dir']).resolve()==a.resolve()
out={'model_a_sha256':stamp['best_model_sha256'],'masks':{},'predicted_inputs':{},'reference_targets':{}}
cover=np.zeros(2000,dtype=int)
for k,n in [('train',1600),('valid',200),('test',200)]:
    path=a.parent/f'acn_split_mask_{k}.npy'
    mask=np.load(path)
    assert mask.dtype==bool and mask.shape==(2000,) and mask.sum()==n
    cover+=mask
    out['masks'][k]=dict(size=n,sha256=sha(path))
    if 'both' in sys.argv: assert sha(b.parent/path.name)==sha(path)
assert (cover==1).all()
for pair in ['12','13','23']:
    for field in ['GDV','GAP']:
        f=f'acn_{field}{pair}.npy'
        x=np.load(gen/f)
        assert np.isfinite(x).all() and x.shape[0]==2000 and not np.array_equal(x,np.load(pool/f))
        assert not (gen/f).is_symlink()
        out['predicted_inputs'][f]=sha(gen/f)
for key in ['R','Z','dENACR12','dENACR13','dENACR23']:
    f='acn_'+key+'.npy'
    assert sha(pool/f)==sha(gen/f)
    out['reference_targets'][f]=sha(pool/f)
if 'both' in sys.argv:
    out['model_b_sha256']=sha(b/'best_model.pt')
    out['structures']=[sha(x/'experiment_structure.pt') for x in (a,b)]
    Path('matched_pair.json').write_text(json.dumps(out,indent=2)+'\n')
print('Model A hash, split membership, predicted inputs and reference labels verified')
