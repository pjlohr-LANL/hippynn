LAMMPS interface
================

Hippynn models can be created from the LAMMPS ML-IAP Unified Abstract Base Class via
:class:`~hippynn.interfaces.lammps_interface.mliap_interface.MLIAPInterface`. These
models can used to calculate LAMMPS interatomic potentials.

To build a LAMMPS ML-IAP Unified model, you must pass the node associated with energy, a list of
species atomic symbols (whose order must agree with the order of the training hyperparameter
``possible_species``), and optionally the device to which to process torch data (e.g. ``"cpu"`` or ``"cuda"``).

Example::

    bundle = load_checkpoint_from_active_directory(map_location="cpu", restart_db=False)
    model = bundle["training_modules"].model
    energy_node = model.node_from_name("HEnergy")
    unified = MLIAPInterface(energy_node, ["Al"], model_device=torch.device("cuda"))
    torch.save(unified, "mliap_unified_hippynn_Al_multilayer.pt")

The interface uses the model's own modules: constructing it moves them to ``model_device`` and casts them
to ``compute_dtype``. To keep the original model where it is, pass a copy of it (e.g. made with ``copy.deepcopy``).

After creating the Unified object, to perform a LAMMPS simulation you may ``pickle`` or
``torch.save`` it for use with a LAMMPS input script.
Example::

    pair_style	mliap unified mliap_unified_hippynn_Al.pt 0
    pair_coeff	* * Al

You may also load it directly into LAMMPS from the `mliappy` Python library.
Example::

    import lammps.mliap
    lammps.mliap.activate_mliappy(lmp)
    lmp.commands_string(before_loading)
    from lammps.mliap.mliap_unified_lj import MLIAPUnifiedLJ
    unified = MLIAPUnifiedLJ(["Ar"])
    lammps.mliap.load_unified(unified)
    lmp.commands_string(after_loading)

Note that you must call ``lammps.mliap.activate_mliappy()`` before loading the unified model.
Here ``before_loading`` would be a string of commands up to but not including
the ``pair_style mliap unified`` command in lammps, and ``after loading`` would be the commands
to run including the ``pair_style`` command and anything to run afterwards.


Per-atom outputs
----------------

Other per-atom outputs of the model, such as charges or classification scores, can be computed with the energy.
Pass them as ``atom_properties``, a dictionary of names to per-atom nodes. After each force evaluation,
``unified.atom_property_values`` maps each name to a tensor whose first dimension is the local atoms in LAMMPS
order. Additional dimensions, such as the class channels, retain their model shape. The interface calls
``unified.atom_property_callback(values, data)`` if it is set::

    unified = MLIAPInterface(energy_node, ["O", "H"], atom_properties={"charges": charge_node.atom_charges})

    def to_lammps(values, data):
        # Local atoms come first in LAMMPS' per-atom arrays.
        charges = lmp.numpy.extract_atom("q")
        charges[: len(values["charges"])] = values["charges"].reshape(-1).cpu().numpy()

    unified.atom_property_callback = to_lammps

Writing the charges ``q`` needs an atom style that stores them, such as ``charge`` or ``full``.
The callback runs inside the pair style's force computation, so fixes later in the same step, such as
``fix efield``, and computes and dumps that read LAMMPS' host arrays see the new values. With KOKKOS, a style that
reads its own device copy of an array may not see a host write. Only the local atoms are written; ghost atoms
keep the values LAMMPS last communicated. The values are in the model's units: ``energy_unit`` and ``distance_unit``
aren't applied to them. A step without local atoms, or one whose model evaluation fails, leaves
``atom_property_values`` empty. If the callback raises an exception, it propagates unchanged and LAMMPS stops
with an error; the step's energies, forces and ``atom_property_values`` are already set.

The callback belongs to the Python object and isn't saved when the interface is pickled. A model that a LAMMPS input
script loads from a file computes the values, but passes them nowhere until a callback is set.

An ensemble made with :func:`~hippynn.graphs.make_ensemble` can report how much its members disagree on each atom's
energy. Use the mean of the atom energies as the energy, and their standard deviation as a property::

    graph, info = make_ensemble(models)  # each member's atom energy node has db_name="atomenergies"
    atom_energies = graph.unique_node_from_name("ensemble_atomenergies")
    unified = MLIAPInterface(atom_energies.mean, ["O", "H"],
                             atom_properties={"atom_energy_std": atom_energies.std})

This is the sample standard deviation over the members, so it needs at least two of them. It depends on how each
member divides the energy among atoms, including its reference energies, and doesn't estimate the error of the
forces. The spread of the total energy comes from each member's energy summed over all atoms and ranks; adding up the
per-atom standard deviations gives an upper bound.


Using LAMMPS activation communication
-------------------------------------

When using multiple interaction layers, it is normally necessary to increase the size of the halo region
so that atoms from neighboring processors can be seen at a distance equal to the total interaction length
of the model. However, the environment flag HIPPYNN_COMM_FEATURES_LAMMPS allows for hippynn to message-pass
the activations and their gradients through LAMMPS's MPI infrastructure and thereby broadcast the neuron
values to the appropriate halo region, meaning that the halo only has to be as large as a single
interaction layer. This requires using the kokkos variant of LAMMPS-MLIAP.

Please note that this does not necessarily guarantee a speed increase. The trade-off of enabling this
feature is to use more communication per atom, but in reducing the number of atoms that need to be
communicated as well as the the number of atoms which the neural network needs to be applied to. This
does mean that the expected memory cost should go down when HIPPYNN_COMM_FEATURES_LAMMPS is active.
However, whether the simulation is overall faster or slower can depend on many other aspects of
the simulation setup, such as how it is partitioned across processors, what the structure of the
model is, and many factors in the underlying hardware.

For more information, see the `LAMMPS mliap documentation <lammps_mliap_docs_>`_ and
the `LAMMPS kokkos documentation <lammps_kokkos_docs_>`_

.. _lammps_mliap_docs: https://docs.lammps.org/pair_mliap.html
.. _lammps_kokkos_docs: https://docs.lammps.org/Speed_kokkos.html
