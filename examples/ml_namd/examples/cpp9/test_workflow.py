"""Run with python -m unittest discover -s examples/ml_namd/examples/cpp9."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import h5py

spec=importlib.util.spec_from_file_location('cpp_workflow',Path(__file__).with_name('workflow.py'))
w=importlib.util.module_from_spec(spec); spec.loader.exec_module(w)


class WorkflowTests(unittest.TestCase):
    def test_benchmark_launcher_isolates_both_stages(self):
        """Use a stand-in for Python to check the Slurm command without a GPU."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            run = root/'prepared'
            (run/'split').mkdir(parents=True)
            (run/'split/acn_split_mask_train.npy').touch()
            repo = w.ROOT.parents[1]
            launcher = Path(__file__).with_name('run.sbatch').resolve()
            stub = root/'python'
            stub.write_text('#!/bin/bash\n[[ "$1" == -c ]] && exit 0\n'
                            'printf "%s\\n" "$@" >> "$RUN.args"\n')
            stub.chmod(0o700)
            env = dict(PATH=os.environ['PATH'], SLURM_SUBMIT_DIR=str(repo), PY=str(stub),
                       RUN=str(run), BENCH_DIR=str(root/'results'), FEATURES='45')
            for stage, pool in [('A', 'pool'), ('B', 'genA_pool')]:
                source = run/pool
                source.mkdir(parents=True)
                (source/'acn_R.npy').touch()
                if stage == 'B':
                    env.update(STAGE='B', BATCHES='2 8')
                    result = subprocess.run(['bash', launcher], cwd=root, env=env, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(b'gena', result.stdout)
                    for key in ('GDV', 'GAP'):
                        for pair in w.PAIRS:
                            (source/f'acn_{key}{pair}.npy').touch()
                subprocess.run(['bash', launcher], cwd=root, env=env, check=True, capture_output=True)
                out, = (root/'results').glob(f'{stage}-*')
                self.assertEqual((out/pool).resolve(), source)
                self.assertEqual((out/'split').resolve(), run/'split')
                args = (root/'prepared.args').read_text().splitlines()
                self.assertEqual(args[1:], ['profile', '--stage', stage, '--run', str(out),
                                             '--features', '45', '--batches', *env.get('BATCHES', '1 16 64').split()])
                (root/'prepared.args').unlink()
                self.assertFalse((run/f'{stage}.inp').exists())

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

    def test_profile_selects_and_replays_qualified_variant(self):
        """A bad gradient and excessive memory each disqualify a faster timing."""
        import torch

        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run/'pool').mkdir()
            np.save(run/'pool/acn_R.npy', np.zeros((80, 90, 3)))
            (run/'split').mkdir()
            np.save(run/'split/acn_split_mask_train.npy',np.arange(80)%2==0)
            self.assertEqual(set(w.training_rows(run,run/'pool')),set(range(0,80,2)))
            args = SimpleNamespace(run=run, stage='A', epochs=1, resume=False, device='cuda',
                                   features=96, batches=[1, 16, 32, 64])

            def profile_case(cmd, **kwargs):
                options = dict(zip(cmd[3::2], cmd[4::2], strict=True))
                batch = int(options['--batch'])
                backend, schedule = options['--backend'], options['--schedule']
                self.assertEqual(options['--features'], '96')
                bad = backend=='triton' and schedule=='premix'
                mode = options['--mode']
                if mode == 'train':
                    snapshot = {'outputs': {'e': torch.ones(1)}, 'gradients': {'w': torch.tensor(float(bad))}}
                    torch.save(snapshot, w.parity_path(run, 'A', backend, schedule, 96, batch))
                w.write_json(run/'profile_case.json', dict(
                    mode=mode, batch=batch, backend=backend, schedule=schedule, n_features=96,
                    peak_reserved=81 if batch > 16 and mode == 'eval' else 80, total=100,
                    peak_allocated=50, kernel_families={'USE_ENV_KERNELS': [backend]},
                    seconds=0.01 if bad else (1.0 if schedule=='auto' else (2.0 if schedule=='premix' else 3.0))))
                return SimpleNamespace(returncode=0)

            with patch.object(w, 'source_commit', return_value='tested'), \
                    patch.object(w, 'profile_device', return_value={'gpu': 'A100'}):
                with patch.object(w.subprocess, 'run', side_effect=profile_case):
                    w.profile(args)
                result = json.loads((run/'profile_A.json').read_text())
                self.assertEqual(result['batch'], 16)
                self.assertEqual(result['n_features'],96)
                with self.assertRaisesRegex(ValueError, 'Reprofile'):
                    w.read_profile(run,'A',145)
                self.assertTrue((run/'profile_A.csv').is_file())
                self.assertTrue((run/'profile_A_triton_auto_96_16_train.log').is_file())
                self.assertTrue((run/'parity_failure_A_triton_premix_96_1.json').exists())
                self.assertFalse(list(run.glob('profile_*_64_train.log')))
                with patch.object(w.subprocess, 'run') as generate:
                    w.gena(args)
                self.assertEqual(generate.call_args.kwargs['env']['HIPPYNN_INTERACTION_SCHEDULE'], 'premix')
                with patch.object(w.subprocess, 'run') as train:
                    w.train(args)
                env = train.call_args.kwargs['env']
                self.assertEqual(env['HIPPYNN_INTERACTION_SCHEDULE'], 'auto')
                self.assertIn('n_features = 96\n',(run/'A.inp').read_text())
                self.assertIn('n_features = 96\n',w.config(args,'B',16,1).read_text())
                with patch.object(w, 'profile_device', return_value={'gpu': 'MI250X'}):
                    with self.assertRaisesRegex(ValueError, 'Reprofile'):
                        w.train(args)
            with patch.object(w, 'source_commit', return_value='newer'):
                with self.assertRaisesRegex(ValueError, 'Reprofile'):
                    w.train(args)

    def test_reference_oom_requires_full_batch_parity(self):
        """A passing small batch cannot qualify a larger, unchecked batch."""
        import torch
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run/'genA_pool').mkdir()
            np.save(run/'genA_pool/acn_R.npy', np.zeros((8, 90, 3)))
            (run/'split').mkdir()
            np.save(run/'split/acn_split_mask_train.npy',np.ones(8,dtype=bool))
            args = SimpleNamespace(run=run, stage='B', features=145, batches=[1, 4, 8])

            def run_case(a, case, mode, chunk=None):
                size = case['batch']
                if case['backend'] == 'False' and size > 1:
                    if mode != 'reference' or size == 8 or chunk > 1:
                        return False
                if mode != 'eval':
                    torch.save({'outputs': {'e': torch.ones(size)}, 'gradients': {'w': torch.ones(1)}},
                               w.parity_path(run, a.stage, **case))
                w.write_json(run/'profile_case.json', dict(
                    **case, mode=mode, seconds=1., peak_allocated=10, peak_reserved=20,
                    total=100, kernel_families={}))
                return True

            with patch.object(w, 'profile_device', return_value={'gpu': 'A100'}), \
                    patch.object(w, 'source_commit', return_value='test'), \
                    patch.object(w, 'run_profile_case', side_effect=run_case):
                w.profile(args)
                winner = w.read_profile(run, 'B', args.features)
                self.assertEqual((winner['batch'], winner['parity_batch'], winner['reference_chunk']), (4, 4, 1))
                cases = json.loads((run/'profile_B_cases.json').read_text())
                self.assertTrue(any(r['batch']==8 and r['result']=='no_reference' for r in cases))
                with patch.object(w, 'run_profile_case', side_effect=RuntimeError('interrupted')):
                    with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                        w.profile(args)
                self.assertFalse((run/'profile_B.json').exists())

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
            self.assertAlmostEqual(json.loads((d/'run/dataset.json').read_text())['energy_offset'],-56537.)

    @unittest.skipUnless(sys.version_info >= (3,14), 'Current HIPPYNN requires Python 3.14')
    def test_training_graph_forward_backward(self):
        import torch
        import hippynn
        import unified_training as ut
        torch.set_num_threads(1)
        torch.manual_seed(42)
        def schedule(name):
            hippynn.settings.INTERACTION_SCHEDULE=name
            hippynn.custom_kernels.clear_caches()
        self.addCleanup(schedule,hippynn.settings.INTERACTION_SCHEDULE)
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
            schedule('postmix')
            output=modules.model(*[data[k] for k in info['inputs']])
            value=modules.loss(*output,*[data[k] for k in info['targets']])[0]
            self.assertTrue(torch.isfinite(value))
            value.backward()
            self.assertTrue(any(p.grad is not None for p in modules.model.parameters()))
            reference=w.gradient_snapshot(modules.model)
            self.assertTrue(reference)
            split = w.recompute_reference(modules.model, modules.loss,
                                          [data[k] for k in info['inputs']],
                                          [data[k] for k in info['targets']], chunk=1)
            torch.testing.assert_close(split['gradients'], reference, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(split['outputs'],
                                       {n.name: x.detach() for n, x in zip(modules.model.nodes_to_compute, output)},
                                       atol=1e-4, rtol=1e-4)
            schedule('premix')
            modules.model.zero_grad(set_to_none=True)
            mixed=modules.model(*[data[k] for k in info['inputs']])
            torch.testing.assert_close(mixed,output,atol=1e-4,rtol=1e-4)
            mixed_loss=modules.loss(*mixed,*[data[k] for k in info['targets']])[0]
            mixed_loss.backward()
            torch.testing.assert_close(w.gradient_snapshot(modules.model),reference,atol=1e-4,rtol=1e-4)
            self.assertTrue(all(w.kernel_selection(hippynn).values()))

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
