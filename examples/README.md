Example files for HIPPYNN 
-------------------------

The files in this directory provide examples for hippynn.
Because hippynn is for training and running machine learning models,
it requires data to run! Our example files typically contain
a header which describes where to get the data in order to run the example.
Occasionally an example file for running a model depends on running a
different example for training that model.


Suggested Starting Points
-------------------------

- If you're looking to get a basic picture of how hippynn works, see
``barebones.py``, which is about as simple of an example as can function.
If you have a basic understanding but want to see more details,
check out the jupyter notebooks ``graph_exploration.ipynb``.

- If you're looking to customize a nicely constructed training script,
 look into ``ani1x_training.py``. This trains to a large dataset
 known as ani1x, and separates out the various aspects of the 
 library as well as demonstrating how they interact together.
 It has many optional features included. 

- If you want to train charges or dipoles, see ``QM9_example.py``.  
 Prepare the data first from the raw download with ``process_QM9_data.py``.

- If you want to see how to use a model with ase or lammps,
first train a model with ``ani_aluminum_example.py``. 
Then check out ``ase_example.py`` or the ``examples/lammps/``
directory respectively.

Energy and force training
-------------------------

Run the following from the repository root with HIPPYNN installed.
The example generates a small bond scan in memory.

```bash
python examples/force_training.py
python examples/force_training.py --states 4 --network hop
```

Start with one ground-state energy and its negative coordinate gradient.
For four adiabatic states, four energy heads share the same network.
Each state has its own energy and force targets. The loss adds RMSE and
MAE for each target and a single regularization term for the network.
One backward pass through the loss updates all heads and the shared
weights. The example also accepts `--network vec` and `--network quad`.
The analytic data illustrate the training loop and have no fitted
physical units.

Timing complete updates
-----------------------

`benchmark_force_training.py` reuses the example's graph, loss and
AdamW update. It repeats one deterministic synthetic batch on the
selected device. This isolates compute from disk reads and transfers.
Use a fresh process for each setting. For a quick CPU check, run

```bash
OMP_NUM_THREADS=1 HIPPYNN_USE_CUSTOM_KERNELS=False HIPPYNN_USE_ENV_KERNELS=pytorch_raw \
    python examples/benchmark_force_training.py --batch 2 --width 16 --steps 5
```

For a GPU comparison, keep the network, dimensions, seed and number
of updates identical across processes. The PyTorch device name
`cuda` also applies to ROCm. Use `--device mps` with a supported backend
on Apple GPUs. This example compares three layer schedules for each
of two backends.

```bash
for backend in False triton; do
    for schedule in auto premix postmix; do
        HIPPYNN_USE_CUSTOM_KERNELS=$backend HIPPYNN_INTERACTION_SCHEDULE=$schedule \
            python examples/benchmark_force_training.py --network hop --device cuda \
                --states 4 --width 145 --batch 64 --atoms 15
    done
done
```

Use `--states 1` for the ground state. Increase `--atoms` for larger systems.
The last output line is JSON. The first update includes optimizer setup
and possible compilation. Additional warmups precede synchronized timings
of gradient clearing, prediction, force construction, loss, backward and
the optimizer step. Throughput counts molecules per second using the
median elapsed time. CUDA and ROCm also report peak allocated and reserved
bytes after warmup, including the resident batch, model and optimizer.
Inspect the layer orders and bound kernel families before comparing runs.
Individual operations may fall back for unsupported devices or shapes.
Repeat in reverse order to check variability. These timings do not
measure convergence or data loading.
