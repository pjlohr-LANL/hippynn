"""Read the trainer's final full split evaluations at the best validation checkpoint."""
import os, pickle, io, csv, json, math
from pathlib import Path
import numpy as np
import torch
from hippynn.experiment.metric_tracker import MetricTracker

class LocalCPU(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('torch.storage','_load_from_bytes'):
            return lambda data:torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
        return super().find_class(module,name)

def nested(d):
    return {s:{k:float(v) for k,v in vals.items()} for s,vals in d.items()}

def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))

def run():
    pool=Path(os.environ['POOL'])
    gen=Path(os.environ['GENA'])
    a=Path(os.environ['MODEL_A'])
    masks={s:np.load(a.parent/f'acn_split_mask_{s}.npy') for s in ['train','valid','test']}
    metrics={}
    by_split=[]
    curves=[]
    for model in ['A','B']:
        d=Path(os.environ['MODEL_'+model])
        with (d/'training_metrics.pkl').open('rb') as f:mt=LocalCPU(f).load()
        assert isinstance(mt,MetricTracker)
        epochs=[nested(x) for x in mt.epoch_metric_values]
        split=nested(mt.other_metric_values['FinalTraining'])
        vals=[e['valid']['Loss'] for e in epochs]
        print(model,len(epochs),'first',vals[0],'best',min(vals),'last',vals[-1],'best epoch (1-based)',1+np.argmin(vals))
        print('keys',list(split['test']))
        assert len(epochs)==20 and all(math.isfinite(v) for v in vals)
        assert np.isclose(min(vals),split['valid']['Loss'],rtol=1e-4,atol=1e-6)
        metrics[model]=dict(epochs=len(vals),best_epoch_1based=int(1+np.argmin(vals)),validation_loss=vals,training_seconds=sum(mt.epoch_times),final=split)
        for idx,epoch in enumerate(epochs):
            curves.append(dict(model=model,epoch=idx+1,train_subsample_loss=epoch['train']['Loss'],validation_loss=epoch['valid']['Loss']))
        for s,values in split.items():
            for k,v in values.items():
                assert math.isfinite(v)
                by_split.append(dict(model=model,split=s,metric=k,value=v))
    def read(key):
        return np.load(pool/('acn_'+key+'.npy')).astype(np.float64)
    summary={}
    for s,mask in masks.items():
        sub={}
        for prop,keys in [('energy',['sE'+str(i) for i in range(4)]),('force',['F'+str(i) for i in range(4)]),('coupling',['dENACR'+k for k in ['12','13','23']])]:
            x=metrics['B' if prop=='coupling' else 'A']['final'][s]
            suffix='PhLess' if prop=='coupling' else ''
            actual=[k for k in x if k.endswith('-'+suffix+'RMSE') and (prop=='coupling' or k.split('-')[0] in keys)]
            assert len(actual)==len(keys),actual
            baseline=np.stack([read(key)[mask]-(read(key)[masks['train']].mean() if prop=='energy' else 0) for key in keys])
            sub[prop]=dict(rmse=rms([x[k] for k in actual]),mae=float(np.mean([x[k[:-4]+'MAE'] for k in actual])),baseline_rmse=rms(baseline))
        sub['gaps']={}
        for pair in ['12','13','23']:
            pred=np.load(gen/f'acn_GAP{pair}.npy')[mask].reshape(-1)
            ref=read('GAP'+pair)[mask].reshape(-1)
            sub['gaps'][pair]=dict(mae=float(np.abs(pred-ref).mean()),rmse=rms(pred-ref),sign_disagreements=int(np.sum(np.sign(pred)!=np.sign(ref))))
        print(s,sub)
        summary[s]=sub
    Path('metrics.json').write_text(json.dumps(dict(models=metrics,pooled=summary),allow_nan=False,indent=2)+'\n')
    for f,rows in [('metrics.csv',by_split),('curves.csv',curves)]:
        with open(f,'w') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
if __name__=='__main__':run()
