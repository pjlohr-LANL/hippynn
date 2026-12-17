"""Run with python -m unittest discover -s examples/ml_namd/examples/cpp9."""
import importlib.util
from pathlib import Path
import tempfile
import sys
import unittest
import numpy as np
import h5py

spec=importlib.util.spec_from_file_location('cpp_workflow',Path(__file__).with_name('workflow.py'))
w=importlib.util.module_from_spec(spec); spec.loader.exec_module(w)


class WorkflowTests(unittest.TestCase):
    def test_duplicate_split_and_reproducibility(self):
        rng=np.random.default_rng(4)
        R=rng.normal(size=(200,90,3)); R=np.concatenate([R,R+12])
        gap=np.tile(np.linspace(0,2,200),2)
        masks=w.grouped_masks(R,gap)
        for key,mask in masks.items():
            np.testing.assert_array_equal(mask[:200],mask[200:])
            np.testing.assert_array_equal(mask,w.grouped_masks(R,gap)[key])
        np.testing.assert_array_equal(sum(m.astype(int) for m in masks.values()),1)

    def test_kernel_environment_is_explicit(self):
        reference=w.kernel_env('False')
        self.assertEqual(reference['HIPPYNN_USE_ENV_KERNELS'],'pytorch_raw')
        self.assertEqual(reference['HIPPYNN_USE_POLYNOMIAL_KERNELS'],'pytorch')
        optimized=w.kernel_env('triton','premix')
        self.assertEqual(optimized['HIPPYNN_INTERACTION_SCHEDULE'],'premix')
        self.assertEqual(optimized['HIPPYNN_USE_POLYNOMIAL_KERNELS'],'auto')
        self.assertEqual(optimized['HIPPYNN_USE_INDEXMUL_KERNELS'],'auto')

    def test_phase_scores(self):
        truth=np.arange(24).reshape(2,12)
        self.assertEqual(w.scores(-truth,truth,True)['rmse'],0)
        self.assertGreater(w.scores(-truth,truth)['rmse'],0)

    def test_missing_virtual_source(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'vds.h5'
            layout=h5py.VirtualLayout(shape=(2,3),dtype='float64')
            layout[:]=h5py.VirtualSource('absent.h5','data',shape=(2,3))
            with h5py.File(p,'w') as f: f.create_virtual_dataset('data',layout)
            with h5py.File(p,'r') as f:
                with self.assertRaisesRegex(ValueError,'missing virtual source'): w.validate_sources(f)

    def test_converter_scaling_and_offset(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); (d/'source/h5store').mkdir(parents=True)
            rng=np.random.default_rng(2); n=200
            energies=np.arange(n)[:,None]*.001 + np.arange(4)[None,:]*.2
            with h5py.File(d/'source/h5store/data-0000.h5','w') as f:
                g=f.create_group('C54_H36')
                g['species']=np.array([b'C']*54+[b'H']*36)
                g['coordinates']=rng.normal(size=(n,90,3))
                g['nac_pairs']=[[1,2],[1,3],[2,3]]
                g['nacr']=np.ones((n,3,90,3))*2
                g['absolute_state_energies']=energies-56537.
                g['_id']=np.array([f'id-{i}'.encode() for i in range(n)])
                for k in range(4):
                    g[f'E{k}']=energies[:,k]
                    g[f'F{k}']=rng.normal(size=(n,90,3))
            # Repackage into real bounded virtual parts, as in the V4 backup.
            source=d/'source/h5store/data-0000.h5'
            with h5py.File(source,'r+') as f:
                g=f['C54_H36']
                payload={k:g[k][:] for k in g if k not in ('species','nac_pairs')}
                for part,start in enumerate((0,100)):
                    with h5py.File(source.parent/f'part-{part}.h5','w') as partfile:
                        pg=partfile.create_group('C54_H36')
                        for k,value in payload.items(): pg[k]=value[start:start+100]
                for k,value in payload.items():
                    del g[k]
                    layout=h5py.VirtualLayout(shape=value.shape,dtype=value.dtype)
                    for part,start in enumerate((0,100)):
                        layout[start:start+100]=h5py.VirtualSource(f'part-{part}.h5',f'/C54_H36/{k}',shape=(100,*value.shape[1:]))
                    g.create_virtual_dataset(k,layout)
                loaded=w.read_group(g)
                for k,value in payload.items(): np.testing.assert_array_equal(loaded[k],value)
            w.prepare(SimpleNamespace(data=d/'source',run=d/'run'))
            np.testing.assert_allclose(w.array(d/'run/pool','dENACR13'),.8)
            np.testing.assert_allclose(w.array(d/'run/pool','sE0'),energies[:,0])
            self.assertEqual(w.array(d/'run/pool','Z').shape,(n,90))
            import json
            self.assertAlmostEqual(json.loads((d/'run/dataset.json').read_text())['energy_offset'],-56537.)

    @unittest.skipUnless(sys.version_info >= (3,14), 'Current HIPPYNN requires Python 3.14')
    def test_training_graph_forward_backward(self):
        import torch
        import hippynn
        import unified_training as ut
        torch.set_num_threads(1)
        torch.manual_seed(42)
        for stage in ('A','B'):
            cfg=ut.TrainingConfig(n_atoms=90,possible_species=[0,1,6],n_features=4,
                n_sensitivities=4,n_interaction_layers=1,n_atom_layers=1,
                train_energies=stage=='A',train_forces=stage=='A',train_scaled_nacrs=stage=='B',
                scaled_nacr_head='direct_vector_v3',targeted_scaled_nacr_pairs=[(1,2),(1,3),(2,3)])
            _,states,pairs=ut.determine_states(cfg)
            z=hippynn.graphs.inputs.SpeciesNode(db_name='Z')
            r=hippynn.graphs.inputs.PositionsNode(db_name='R')
            net=ut.build_network(z,r,cfg.network_params,1,cfg.l_max,cfg.n_max)
            nodes=ut.build_graph_nodes(cfg,net,z,r,states,pairs)
            loss,valid=ut.build_loss(cfg,nodes,net,states,pairs)
            plotter=ut.build_plotters(cfg,nodes,net,states,pairs)
            modules,info=hippynn.experiment.assemble_for_training(loss,valid,plot_maker=plotter)
            Z=torch.zeros(2,90,dtype=torch.long); Z[:,:4]=torch.tensor([6,6,1,1])
            R=torch.zeros(2,90,3); R[:,:4]=torch.tensor([[0.,0.,0.],[1.4,0.,0.],[0.,1.4,0.],[0.,0.,1.4]])
            data={'Z':Z,'R':R}
            for k in range(4):
                data[f'sE{k}']=torch.ones(2,1)*k
                data[f'F{k}']=torch.zeros(2,90,3)
            for pair in w.PAIRS:
                data['GDV'+pair]=torch.rand(2,270)
                data['GAP'+pair]=torch.ones(2,1)
                data['dENACR'+pair]=torch.rand(2,270)
            output=modules.model(*[data[k] for k in info['inputs']])
            value=modules.loss(*output,*[data[k] for k in info['targets']])[0]
            self.assertTrue(torch.isfinite(value))
            value.backward()
            self.assertTrue(any(p.grad is not None for p in modules.model.parameters()))
            reference=w.gradient_snapshot(modules.model)
            self.assertTrue(reference)
            old_schedule=hippynn.settings.INTERACTION_SCHEDULE
            try:
                hippynn.settings.INTERACTION_SCHEDULE='premix'
                modules.model.zero_grad(set_to_none=True)
                mixed=modules.model(*[data[k] for k in info['inputs']])
                torch.testing.assert_close(mixed,output,atol=1e-4,rtol=1e-4)
                mixed_loss=modules.loss(*mixed,*[data[k] for k in info['targets']])[0]
                mixed_loss.backward()
                torch.testing.assert_close(w.gradient_snapshot(modules.model),reference,atol=1e-4,rtol=1e-4)
                self.assertTrue(all(w.kernel_selection(hippynn).values()))
            finally:
                hippynn.settings.INTERACTION_SCHEDULE=old_schedule

    def test_gdv_generalizes_preserves_legacy(self):
        # The helper depends only on NumPy, so isolate it from optional model imports.
        import ast
        source=w.HANDOFF/'hiphop_predictor_v3.py'
        tree=ast.parse(source.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build_gdv_from_forces')
        ns={'np':np}; exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
        for atoms in (15,90):
            forces={1:np.ones((2,atoms,3)),2:np.zeros((2,atoms,3))}
            result=ns['build_gdv_from_forces'](['12'],forces)['12']
            self.assertEqual(result.shape,(2,3*atoms))
            np.testing.assert_array_equal(result,1)


if __name__=='__main__': unittest.main()
