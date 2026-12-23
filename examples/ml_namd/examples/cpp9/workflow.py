#!/usr/bin/env python3
"""CPP9 accepted-label conversion, A/B training, profiling, and held-out evaluation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'scripts/training'
TOOLS = TRAIN / 'tools'
HANDOFF = ROOT / 'scripts/fssh_mlip/enol_ef_nacr_developer_handoff/src'
for directory in (HANDOFF, TOOLS, TRAIN):
    sys.path.insert(0, str(directory))
PAIRS = ('12', '13', '23')

# Compare the same HIP-HOP training objective across available schedules.
PROFILE_VARIANTS = (
    ('False', 'postmix'),
    ('False', 'premix'),
    ('triton', 'auto'),
    ('triton', 'postmix'),
    ('triton', 'premix'),
)


def kernel_env(backend, schedule='postmix'):
    env=dict(os.environ,HIPPYNN_USE_CUSTOM_KERNELS=backend,
             HIPPYNN_INTERACTION_SCHEDULE=schedule,HIPPYNN_TRITON_AUTOTUNE='fast')
    accelerated=backend not in ('False','pytorch')
    for family in ('ENV','TENSOR_ENV','INDEXMUL','POLYNOMIAL'):
        env[f'HIPPYNN_USE_{family}_KERNELS']='auto' if accelerated else ('pytorch_raw' if family=='ENV' else 'pytorch')
    return env


def kernel_selection(hippynn):
    from hippynn.custom_kernels.registry import (MessagePassingKernels, TensorMessagePassingKernels,
                                                 IndexMulKernels, PolynomialKernels)
    backend=hippynn.custom_kernels.CUSTOM_KERNELS_ACTIVE
    result={}
    for family in (MessagePassingKernels,TensorMessagePassingKernels,IndexMulKernels,PolynomialKernels):
        selected=family.select_implementation(backend)
        result[family.setting]=[name for name in family.get_available_implementations()
                               if family.get_implementation(name) is selected]
    return result


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def array(pool, key):
    return np.load(Path(pool) / f'acn_{key}.npy', mmap_mode='r')


def validate_sources(f, cache=None):
    """HDF5 silently supplies fill values for missing virtual sources: fail first."""
    import h5py
    cache = {} if cache is None else cache
    def check(name, item):
        if isinstance(item, h5py.Dataset) and item.is_virtual:
            for source in item.virtual_sources():
                filename = Path(os.fsdecode(source.file_name))
                if str(filename) == '.':
                    continue
                if not filename.is_absolute():
                    filename = Path(f.filename).parent / filename
                if filename not in cache:
                    if not filename.is_file():
                        raise ValueError(f'{name}: missing virtual source {filename}')
                    with h5py.File(filename, 'r') as backing:
                        names=[]
                        backing.visit(names.append)
                        cache[filename]=set(names)
                if os.fsdecode(source.dset_name).lstrip('/') not in cache[filename]:
                    raise ValueError(f'{filename}: missing {source.dset_name}')
    f.visititems(check)


def read_group(g):
    """Read bounded ALF parts once instead of reopening each part for every field."""
    import h5py
    keys=['coordinates','species','nac_pairs','nacr','absolute_state_energies','_id']
    keys += [f'{kind}{k}' for kind in ('E','F') for k in range(4)]
    if not g['coordinates'].is_virtual:
        return {k:g[k][:] for k in keys}
    def mapping(dataset):
        result=[]
        for v in dataset.virtual_sources():
            start,end=v.vspace.get_select_bounds()
            if start[1:]!=(0,)*(dataset.ndim-1) or end[1:]!=tuple(n-1 for n in dataset.shape[1:]):
                raise ValueError('Expected whole-frame virtual mappings')
            if v.vspace.get_select_npoints()!=(end[0]-start[0]+1)*int(np.prod(dataset.shape[1:])):
                raise ValueError('Noncontiguous virtual mapping')
            result.append((os.fsdecode(v.file_name),start[0],end[0]+1))
        return result
    layout=mapping(g['coordinates'])
    output={k:(np.empty(g[k].shape,dtype=g[k].dtype) if g[k].is_virtual else g[k][:]) for k in keys}
    virtual=[k for k in keys if g[k].is_virtual]
    for k in virtual:
        if mapping(g[k])!=layout:
            raise ValueError(f'{k}: different row mapping from coordinates')
        for v in g[k].virtual_sources():
            if os.fsdecode(v.dset_name)!=f'{g.name}/{k}':
                raise ValueError(f'{k}: unexpected backing dataset path')
    shapes={k:g[k].shape for k in virtual}
    group_name=g.name
    coverage=np.zeros(output['coordinates'].shape[0],dtype=np.uint32)
    for filename,start,stop in layout:
        path=Path(filename)
        if not path.is_absolute(): path=Path(g.file.filename).parent/path
        with h5py.File(path,'r') as f:
            for k in virtual:
                value=f[f'{group_name}/{k}'][:]
                if value.shape!=(stop-start,*shapes[k][1:]):
                    raise ValueError(f'{path}/{k}: backing shape does not match virtual rows')
                output[k][start:stop]=value
        coverage[start:stop]+=1
    if not np.all(coverage==1): raise ValueError('Virtual mappings do not partition frames')
    return output


def grouped_masks(R, gap, seed=42):
    """Translation-invariant, rounded coordinate duplicates share a partition."""
    groups = {}
    for i, r in enumerate(R):
        key = hashlib.sha256(np.round(r-r[0], 6).astype('<f8').tobytes()).digest()
        groups.setdefault(key, []).append(i)
    representatives = np.array([v[0] for v in groups.values()])
    values = np.abs(gap[representatives])
    bins = np.digitize(values, np.quantile(values, np.linspace(0, 1, 21))[1:-1])
    rng = np.random.default_rng(seed)
    masks = {k: np.zeros(len(R), dtype=bool) for k in ('train', 'valid', 'test')}
    members = list(groups.values())
    for b in np.unique(bins):
        indices = np.flatnonzero(bins == b)
        rng.shuffle(indices)
        n = len(indices); nt = round(.1*n); nv = round(.1*n)
        for key, ids in [('test', indices[:nt]), ('valid', indices[nt:nt+nv]), ('train', indices[nt+nv:])]:
            for j in ids:
                masks[key][members[j]] = True
    if any(not m.any() for m in masks.values()):
        raise ValueError('Insufficient distinct geometries for all three partitions')
    return masks


def prepare(a):
    import h5py
    pool = a.run / 'pool'
    if pool.exists():
        raise FileExistsError(f'{pool}: use a fresh run directory')
    cache = {}
    rows = {}; provenance = []; source_hashes = {}; species = None
    for shard in sorted((a.data / 'h5store').glob('data-*.h5')):
        source_hashes[shard.name] = digest(shard)
        with h5py.File(shard, 'r') as f:
            validate_sources(f, cache)
            print(f"Reading {shard.name}", flush=True)
            for name, g in f.items():
                if not isinstance(g, h5py.Group):
                    continue
                g = read_group(g)
                z = np.array([{'C':6, 'H':1}[os.fsdecode(x)] for x in g['species'][:]], dtype=np.int64)
                if species is None:
                    species = z
                if not np.array_equal(z, species) or len(z) != 90:
                    raise ValueError('Expected consistent CPP9 atom order and 90 atoms')
                if not np.array_equal(g['nac_pairs'][:], [[1,2],[1,3],[2,3]]):
                    raise ValueError('Unexpected coupling pair order')
                R = g['coordinates'][:]; n = len(R)
                if R.shape != (n,90,3): raise ValueError('Invalid coordinate shape')
                energies = np.stack([g[f'E{k}'][:] for k in range(4)], axis=1)
                offsets = g['absolute_state_energies'][:] - energies
                offset = float(np.median(offsets))
                if not np.allclose(offsets, offset, atol=1e-7, rtol=0):
                    raise ValueError('Inconsistent energy shift')
                if rows and abs(offset - energy_offset) > 1e-7:
                    raise ValueError('Energy shift changed between shards')
                energy_offset = offset
                batch = {'R': R, 'Z': np.broadcast_to(z, (n,len(z))).copy()}
                for k in range(4):
                    batch[f'sE{k}'] = energies[:, k]
                    batch[f'F{k}'] = g[f'F{k}'][:]
                    if batch[f'F{k}'].shape != (n,90,3): raise ValueError(f'Invalid F{k} shape')
                nacr = g['nacr'][:]
                if nacr.shape != (n,3,90,3):
                    raise ValueError('Invalid coupling shape')
                for p, (i,j) in enumerate(((1,2),(1,3),(2,3))):
                    gap = energies[:,j] - energies[:,i]
                    batch[f'GAP{i}{j}'] = gap
                    batch[f'dENACR{i}{j}'] = (nacr[:,p] * gap[:,None,None]).reshape(n,-1)
                for k,v in batch.items():
                    if not np.isfinite(v).all():
                        raise ValueError(f'{shard}/{name}/{k}: nonfinite values')
                    rows.setdefault(k, []).append(v)
                provenance.extend((shard.name,name,os.fsdecode(x)) for x in g['_id'][:])
    if not rows:
        raise ValueError('No accepted labels found')
    if len({p[2] for p in provenance}) != len(provenance):
        raise ValueError('Duplicate source IDs')
    pool.mkdir(parents=True)
    for k, chunks in rows.items():
        np.save(pool/f'acn_{k}.npy', np.concatenate(chunks))
    masks = grouped_masks(array(pool,'R'), array(pool,'GAP12'))
    split = a.run/'split'; split.mkdir()
    for k,m in masks.items():
        np.save(split/f'acn_split_mask_{k}.npy',m)
    write_json(a.run/'frames.json',provenance)
    write_json(a.run/'dataset.json',dict(frames=len(provenance),species=species.tolist(),
        energy_offset=energy_offset,source_hashes=source_hashes,
        split={k:int(m.sum()) for k,m in masks.items()},seed=42,
        units=dict(R='angstrom',sE='eV',F='eV/angstrom',dENACR='eV/angstrom')))


def subset(a):
    """Prepare a smoke run with up to 1000 rows, preserving the production partition."""
    if (a.run/'pool').exists(): raise FileExistsError('Smoke pool already exists')
    source=a.data.resolve()
    rng=np.random.default_rng(42)
    masks={k:np.load(source/f'split/acn_split_mask_{k}.npy') for k in ('train','valid','test')}
    selected=[]
    for k,count in [('train',800),('valid',100),('test',100)]:
        ids=np.flatnonzero(masks[k]); selected.extend(rng.choice(ids,min(count,len(ids)),replace=False))
    selected=np.sort(selected)
    (a.run/'pool').mkdir(); (a.run/'split').mkdir()
    for p in (source/'pool').glob('acn_*.npy'):
        np.save(a.run/'pool'/p.name,np.load(p,mmap_mode='r')[selected])
    for k,mask in masks.items(): np.save(a.run/f'split/acn_split_mask_{k}.npy',mask[selected])
    meta=json.loads((source/'dataset.json').read_text()); meta['frames']=len(selected)
    meta['split']={k:int(m[selected].sum()) for k,m in masks.items()}
    meta['subset_source']=str(source)
    write_json(a.run/'dataset.json',meta)
    frames=json.loads((source/'frames.json').read_text())
    write_json(a.run/'frames.json',[frames[i] for i in selected])


def config(a, stage, batch, epochs, *, profiling=False):
    from config_gen import SPEC
    d = dict(SPEC)
    d.update(network_type='hiphopnn',n_features=a.features,possible_species='0 1 6',n_atoms=90,dataset_prefix='acn_',
        train_energies=str(stage=='A').lower(),train_forces=str(stage=='A').lower(),
        train_tdipoles='false',train_scaled_nacrs=str(stage=='B').lower(),
        include_ground_state='true',force_sign=-1,energy_weight=1.,force_weight=1.,
        stopping_key='Loss', seed=42, batch_size=batch, eval_batch_size=batch, allow_tf32='false',
        max_batch_size=batch,max_epochs=epochs,plot_frequency=1000,
        data_dir=a.run/('pool' if stage=='A' else 'genA_pool'),
        output_dir=a.run/stage/'model')
    if stage=='B':
        d.update(scaled_nacr_head='direct_vector_v3',targeted_scaled_nacr_pairs='12, 13, 23',
            direct_nacr_v2_mode='gdv_pair_mixing_residual',direct_nacr_gap_gate_mode='learned',
            gdv_source='file',gap_file_template='{prefix}GAP{pair}.npy',
            gdv_file_template='{prefix}GDV{pair}.npy',nacr_weight=1.,
            phasesign_corrected_scaled_nacr='false')
    path=a.run/(f'profile_{stage}.inp' if profiling else f'{stage}.inp')
    path.write_text('\n'.join(f'{k} = {v}' for k,v in d.items())+'\n')
    return path


def source_commit():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()


def profile_device():
    """Allow equivalent GPUs on other nodes, but keep backend-dependent results separate."""
    import torch
    import triton
    gpu = torch.cuda.get_device_properties(0)
    return dict(gpu=gpu.name, total=gpu.total_memory, torch=str(torch.__version__),
                cuda=torch.version.cuda, hip=torch.version.hip, triton=triton.__version__)


def read_profile(run, stage, features):
    profile=json.loads((run/f'profile_{stage}.json').read_text())
    if (profile.get('source_commit') != source_commit() or profile.get('stage') != stage
            or profile.get('n_features') != features or profile.get('device') != profile_device()):
        raise ValueError(f'Reprofile stage {stage} with this width, checkout, GPU and software stack')
    return profile


def train(a):
    profile=read_profile(a.run, a.stage, a.features)
    batch=profile['batch']
    modeldir=a.run/a.stage/'model'
    if modeldir.exists() and not a.resume: raise FileExistsError(f'{modeldir}: use --resume or a fresh run')
    cfg=config(a,a.stage,batch,a.epochs)
    if a.resume:
        with cfg.open('a') as f: f.write('restart = true\n')
    command=[sys.executable,str(TOOLS/'run_train_rndsplit.py'),'--config_file',str(cfg),
        '--trainer-dir',str(TRAIN),'--tools-dir',str(TOOLS),'--reuse-masks-from',str(a.run/'split')]
    env=kernel_env(profile['backend'],profile['schedule'])
    if a.stage=='B':
        stamp=json.loads((a.run/'genA_pool/genA_source.json').read_text())
        if stamp['best_model_sha256']!=digest(a.run/'A/model/best_model.pt'):
            raise ValueError('A checkpoint no longer matches genA')
    subprocess.run(command,env=env,check=True)
    if a.stage=='B': write_json(a.run/'B/model/model_a_source.json',stamp)


def gena(a):
    if (a.run/'genA_pool').exists(): raise FileExistsError('genA_pool already exists; use a fresh run')
    read_profile(a.run, 'A', a.features)
    records=json.loads((a.run/'profile_A_cases.json').read_text())
    safe=[r for r in records if r.get('backend')=='False' and r.get('mode')=='eval'
          and r.get('parity_passed')
          and r.get('peak_reserved',float('inf')) <= .8*r.get('total',0)]
    if not safe: raise RuntimeError('No qualified PyTorch batch for genA')
    selected=min(safe,key=lambda r:r['seconds']/r['batch'])
    env=kernel_env('False',selected['schedule'])
    env.update(MODELA_DIR=str(a.run/'A/model'),DATA_DIR=str(a.run/'pool'),
        MODELB_OUT=str(a.run/'genA_pool'),GENA_TRAIN_DIR=str(TRAIN))
    subprocess.run([sys.executable,str(ROOT/'scripts/data_generation/gen_modelA_inputs.py'),
        '--tautomer','cpp9','--chunk',str(selected['batch']),'--device',a.device],env=env,check=True)


def load_predictor(a):
    import unified_training
    import __main__
    for k in dir(unified_training):
        if not k.startswith('__'): setattr(__main__,k,getattr(unified_training,k))
    from modelb_composed_predictor import ModelBComposedPredictor
    meta=json.loads((a.run/'dataset.json').read_text())
    return ModelBComposedPredictor(str(a.run/'A/model'),str(a.run/'B/model'),str(TRAIN),
        device=a.device,dtype='float64',expected_species=meta['species'],energy_offset=meta['energy_offset'])


def scores(pred, ref, phase=False):
    pred=np.asarray(pred).reshape(len(pred),-1); ref=np.asarray(ref).reshape(len(ref),-1)
    if phase:
        sign=np.where((pred*ref).sum(axis=1)<0,-1.,1.)
        pred=pred*sign[:,None]
    err=pred-ref
    return dict(n=len(ref),mae=float(np.abs(err).mean()),rmse=float(np.sqrt((err**2).mean())))


def evaluate(a):
    os.environ.update(kernel_env('False'))
    stamp=json.loads((a.run/'genA_pool/genA_source.json').read_text())
    b_stamp=json.loads((a.run/'B/model/model_a_source.json').read_text())
    if b_stamp['best_model_sha256']!=stamp['best_model_sha256']: raise ValueError('B was trained with another A')
    if stamp['best_model_sha256'] != digest(a.run/'A/model/best_model.pt'):
        raise ValueError('Model A differs from genA provenance')
    predictor=load_predictor(a)
    pool=a.run/'pool'; ids=np.flatnonzero(np.load(a.run/'split/acn_split_mask_test.npy'))
    parts={}
    for start in range(0,len(ids),a.batch):
        idx=ids[start:start+a.batch]
        out=predictor.predict(array(pool,'Z')[idx],array(pool,'R')[idx])
        for kind in ('sE','F','dENACR'):
            for k,v in out[kind].items():
                if not np.isfinite(v).all(): raise ValueError(f'Nonfinite {kind}{k}')
                parts.setdefault(f'{kind}{k}',[]).append(v)
    pred={k:np.concatenate(v) for k,v in parts.items()}
    for k,v in pred.items():
        if k.startswith('sE'): pred[k]=v.reshape(-1)
    report={k:scores(v,array(pool,k)[ids],k.startswith('dENACR')) for k,v in pred.items()}
    for p in PAIRS:
        i,j=map(int,p); gap=array(pool,f'GAP{p}')[ids]
        report[f'GAP{p}']=scores(pred[f'sE{j}']-pred[f'sE{i}'],gap)
        key=f'dENACR{p}'; ref=array(pool,key)[ids]; v=pred[key]
        report[f'norm_{p}']=scores(np.linalg.norm(v,axis=1),np.linalg.norm(ref,axis=1))
        for lo,hi in [(0,.01),(.01,.1),(.1,1),(1,float('inf'))]:
            mask=(np.abs(gap)>=lo)&(np.abs(gap)<hi)
            report[f'{key}_gap_{lo}_{hi}']=scores(v[mask],ref[mask],True) if mask.any() else {'n':0}
    np.savez(a.run/'test_predictions.npz',indices=ids,**pred)
    write_json(a.run/'evaluation.json',report)


def gradient_snapshot(model):
    # GraphModule's numeric module indices can vary with valid topological order.
    # Match parameters by semantic node name rather than those numeric indices.
    result={}
    for node in model.forward_output_list:
        module=model.get_module(node)
        if module is not None:
            for name,param in module.named_parameters():
                if param.grad is not None:
                    key=f'{node.name}/{name}'
                    if key in result: raise ValueError(f'Ambiguous parameter name: {key}')
                    result[key]=param.grad.detach().cpu()
    return result


def parity_path(run, stage, backend, schedule, n_features, batch):
    return run / f'parity_{stage}_{backend}_{schedule}_{n_features}_{batch}.pt'


def training_snapshot(model, outputs):
    import torch
    result = dict(outputs={n.name: x.detach().cpu() for n, x in zip(model.nodes_to_compute, outputs, strict=True)},
                  gradients=gradient_snapshot(model))
    if len(result['outputs']) != len(outputs) or not result['gradients']:
        raise ValueError('Missing gradients or duplicate training output names')
    for group in result.values():
        for name, x in group.items():
            if not torch.isfinite(x).all():
                raise ValueError(f'Nonfinite training snapshot for {name}')
    return result


def recompute_reference(model, lossmod, inputs, targets, chunk):
    """Backpropagate one full-batch loss without holding all force graphs at once."""
    import torch
    batch = len(inputs[0])
    if not 0 < chunk < batch:
        raise ValueError('Reference chunk must be smaller than the batch and positive')

    def predict(start):
        return model(*(x[start:start+chunk].clone() for x in inputs))

    # Each frame is independent. Averaging chunk losses would change the RMSE
    # and its gradients, so concatenate predictions before evaluating the loss.
    starts = range(0, batch, chunk)
    parts = [[x.detach() for x in predict(i)] for i in starts]
    full = []
    for node, values in zip(model.nodes_to_compute, zip(*parts, strict=True), strict=True):
        if values[0].ndim == 0:
            if not node.name.startswith('L^P_Reg'):
                raise ValueError(f'Unexpected scalar output {node.name}')
            for value in values[1:]:
                torch.testing.assert_close(value, values[0])
            result = values[0]
        else:
            if any(len(x) != min(chunk, batch-i) for i, x in zip(starts, values, strict=True)):
                raise ValueError(f'Expected one prediction per geometry for {node.name}')
            result = torch.cat(values)
        full.append(result.requires_grad_())
    value = lossmod(*full, *targets)[0]
    if not torch.isfinite(value):
        raise ValueError('Nonfinite reference loss')
    adjoints = torch.autograd.grad(value, full, allow_unused=True)
    model.zero_grad(set_to_none=True)
    for i in starts:
        # Differentiate the shared scalar weight penalty only once.
        active = [(y, g[i:i+chunk] if g.ndim else g)
                  for y, g in zip(predict(i), adjoints, strict=True)
                  if g is not None and (g.ndim or i == 0)]
        torch.autograd.backward(*zip(*active))
        del active
    return training_snapshot(model, full)


def profile_case(a):
    os.environ.update(kernel_env(a.backend, a.schedule))
    import torch
    import hippynn
    import unified_training as ut
    if not torch.cuda.is_available(): raise RuntimeError('GPU profiling requires CUDA')
    torch.manual_seed(42)
    hippynn.settings.WARN_LOW_DISTANCES=False
    cfgpath=config(a,a.stage,a.batch,2,profiling=True)
    cfg=ut.merge_and_resolve(ut.parse_cli_args(['--config_file',str(cfgpath)]),ut.parse_config_file(str(cfgpath)))
    torch.backends.cuda.matmul.allow_tf32=cfg.allow_tf32
    torch.backends.cudnn.allow_tf32=cfg.allow_tf32
    _, states,pairs=ut.determine_states(cfg)
    z=hippynn.graphs.inputs.SpeciesNode(db_name='Z'); r=hippynn.graphs.inputs.PositionsNode(db_name='R')
    if cfg.needs_position_grad: r.requires_grad=True
    net=ut.build_network(z,r,cfg.network_params,choice=1,l_max=cfg.l_max,n_max=cfg.n_max)
    nodes=ut.build_graph_nodes(cfg,net,z,r,states,pairs)
    loss,valid=ut.build_loss(cfg,nodes,net,states,pairs)
    modules,info=hippynn.experiment.assemble_for_training(loss,valid)
    model=modules.model.cuda().train(a.mode != 'eval')
    lossmod=modules.loss.cuda()
    pool=Path(cfg.data_dir)
    # Match training rows across widths, schedules and the numerical reference.
    ids = training_rows(a.run, pool)[:a.batch]
    if len(ids) != a.batch:
        raise ValueError('Insufficient training rows for this batch')
    inputs=[torch.as_tensor(array(pool,k)[ids],device='cuda') for k in info['inputs']]
    targets=[torch.as_tensor(array(pool,k)[ids],device='cuda') for k in info['targets']]
    inputs=[x if not x.is_floating_point() else x.float() for x in inputs]
    targets=[x if not x.is_floating_point() else x.float() for x in targets]
    targets=[x[:,None] if x.ndim==1 else x for x in targets]
    inputs=[x[:,None] if x.ndim==1 else x for x in inputs]
    snapshot = parity_path(a.run, a.stage, a.backend, a.schedule, a.features, a.batch)
    if a.mode == 'reference':
        torch.save(recompute_reference(model, lossmod, inputs, targets, a.chunk), snapshot)
        return
    optim=torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate)
    times=[]
    for step in range(7):
        torch.cuda.synchronize(); start=time.perf_counter()
        optim.zero_grad(set_to_none=True)
        predicted=model(*[x.clone() for x in inputs])
        if a.mode=='train':
            value=lossmod(*predicted,*targets)[0]
            if not torch.isfinite(value): raise ValueError('Nonfinite profile loss')
            value.backward()
            if step==0:
                torch.save(training_snapshot(model, predicted), snapshot)
            optim.step()
            del value
        else:
            # As in Evaluator, keep gradients for forces but release the graph
            # after copying the predictions, before constructing another batch.
            host_outputs = [x.detach().cpu() for x in predicted]
        del predicted
        torch.cuda.synchronize()
        if step==1: torch.cuda.reset_peak_memory_stats()
        if step>=2: times.append(time.perf_counter()-start)
    if a.mode == 'eval' and not all(torch.isfinite(x).all() for x in host_outputs):
        raise ValueError('Nonfinite evaluation outputs')
    result=dict(stage=a.stage,backend=a.backend,schedule=a.schedule,batch=a.batch,mode=a.mode,
        n_features=a.features,allow_tf32=cfg.allow_tf32,
        seconds=float(np.median(times)),peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        **profile_device(),
        active_backend=hippynn.custom_kernels.CUSTOM_KERNELS_ACTIVE,
        tensor_kernel=hippynn.custom_kernels.tensor_envsum.__module__,
        invariant_kernel=hippynn.custom_kernels.hop_invariants.__module__,
        kernel_families=kernel_selection(hippynn))
    write_json(a.run/'profile_case.json',result)


def run_profile_case(a, case, mode, chunk=None):
    """Run each setting in a fresh interpreter. Only GPU memory errors are recoverable."""
    tag = f"{a.stage}_{case['backend']}_{case['schedule']}_{case['n_features']}_{case['batch']}"
    suffix = mode if chunk is None else f'{mode}_{chunk}'
    log = a.run / f'profile_{tag}_{suffix}.log'
    cmd = [sys.executable, __file__, 'profile-case', '--run', str(a.run), '--stage', a.stage,
           '--batch', str(case['batch']), '--backend', case['backend'], '--schedule', case['schedule'],
           '--mode', mode, '--features', str(case['n_features'])]
    if chunk is not None:
        cmd.extend(['--chunk', str(chunk)])
    print(f'Profiling {tag} {suffix}', flush=True)
    with log.open('w') as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        message = log.read_text().lower()
        if 'out of memory' in message or 'outofmemoryerror' in message:
            return False
        raise RuntimeError(f'Profile failed: {log}')
    return True


def save_cases(run, stage, records):
    write_json(run/f'profile_{stage}_cases.json', records)
    columns = ('backend', 'schedule', 'n_features', 'batch', 'mode', 'result', 'seconds',
               'frames_per_second', 'allocated_GiB', 'reserved_GiB', 'parity_passed', 'reference_chunk')
    with (run/f'profile_{stage}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for record in records:
            row = record.copy()
            if 'seconds' in row:
                row['frames_per_second'] = row['batch']/row['seconds']
                row['allocated_GiB'] = row['peak_allocated']/2**30
                row['reserved_GiB'] = row['peak_reserved']/2**30
            writer.writerow(row)


def training_rows(run, pool):
    mask = np.load(run/'split/acn_split_mask_train.npy')
    if mask.dtype != bool or mask.shape != (len(array(pool, 'R')),):
        raise ValueError('Training mask does not match the input pool')
    return np.random.default_rng(42).permutation(np.flatnonzero(mask))


def profile(a):
    import torch
    pool = a.run/('pool' if a.stage == 'A' else 'genA_pool')
    n_frames = len(training_rows(a.run, pool))
    batches = sorted(set(b for b in a.batches if b <= n_frames))
    if not batches or batches[0] < 1:
        raise ValueError('Specify positive batch sizes including one that fits the pool')
    winner = a.run/f'profile_{a.stage}.json'
    # A failed reprofile must not pair a previous winner with the new case logs.
    commit = source_commit()
    winner.unlink(missing_ok=True)
    records, candidates, references = [], [], {}
    for backend, schedule in PROFILE_VARIANTS:
        is_reference = backend == 'False' and schedule == 'postmix'
        for batch in batches:
            case = dict(backend=backend, schedule=schedule, n_features=a.features, batch=batch)
            pair = []
            for mode in ('train', 'eval'):
                if not run_profile_case(a, case, mode):
                    records.append(dict(**case, mode=mode, result='oom'))
                    break
                record = json.loads((a.run/'profile_case.json').read_text())
                pair.append(record)
                records.append(record)

            path = parity_path(a.run, a.stage, **case)
            if is_reference:
                if pair:
                    references[batch] = (path, batch)
                else:
                    # Only a numerical reference. Never enter a split run into timing selection.
                    chunk = min(16, batch//2)
                    while chunk:
                        if run_profile_case(a, case, 'reference', chunk):
                            references[batch] = (path, chunk)
                            break
                        chunk //= 2

            passed = False
            reason = 'no_reference'
            reference_chunk = None
            if pair and batch in references:
                ref_path, reference_chunk = references[batch]
                try:
                    if not is_reference:
                        torch.testing.assert_close(torch.load(ref_path, weights_only=True),
                                                   torch.load(path, weights_only=True), atol=1e-4, rtol=1e-4)
                    passed = True
                    reason = 'ok'
                except AssertionError as exc:
                    reason = 'parity_failed'
                    write_json(a.run/f'parity_failure_{a.stage}_{backend}_{schedule}_{a.features}_{batch}.json',
                               {'error': str(exc)})
            fits = len(pair) == 2 and all(r['peak_reserved'] <= .8*r['total'] for r in pair)
            if passed and not fits:
                reason = 'memory_limit' if len(pair) == 2 else 'incomplete'
            for r in pair:
                r.update(parity_batch=batch if reference_chunk else None, parity_passed=passed,
                         reference_chunk=reference_chunk, result=reason)
            save_cases(a.run, a.stage, records)
            if passed and fits:
                candidates.append(dict(**case, stage=a.stage, parity_batch=batch, reference_chunk=reference_chunk,
                                       kernel_families=pair[0]['kernel_families'],
                                       seconds=sum(r['seconds'] for r in pair)/batch))
    if not candidates:
        raise RuntimeError('No verified configuration fits with 20% memory headroom')
    if source_commit() != commit:
        raise RuntimeError('Checkout changed while profiling. Repeat from a fixed checkout.')
    best = min(candidates, key=lambda x: x['seconds'])
    best.update(source_commit=commit, device=profile_device())
    write_json(winner, best)
    print(f'Selected profile saved in {winner}', flush=True)
    print(json.dumps(best, indent=2), flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','subset','profile','profile-case','train','gena','evaluate'])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--data',type=Path)
    p.add_argument('--stage',choices=['A','B'],default='A')
    p.add_argument('--features',type=int,default=145,help='HIP-HOP width for both models (default 145)')
    p.add_argument('--epochs',type=int,default=300)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--batches',type=int,nargs='+',default=[1,2,4,8,16,32,64])
    p.add_argument('--chunk',type=int,default=16)
    p.add_argument('--device',default='cuda')
    p.add_argument('--backend',choices=['False','triton'],default='triton')
    p.add_argument('--schedule',choices=['postmix','premix','auto','heuristic'],default='postmix')
    p.add_argument('--mode',choices=['train','eval','reference'],default='train')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.features < 1: p.error('--features must be positive')
    a.run=a.run.resolve(); a.run.mkdir(parents=True,exist_ok=True)
    if a.command not in ('prepare', 'subset', 'profile-case'):
        for stage in ('A', 'B'):
            if (a.run/stage/'model').exists():
                from run_train_rndsplit import read_cfg
                if int(read_cfg(a.run/f'{stage}.inp')['n_features']) != a.features:
                    p.error(f'Stage {stage} has a different width. Use a separate run directory.')
    globals()[a.command.replace('-','_')](a)


if __name__=='__main__': main()
