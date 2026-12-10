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

The callback runs inside the pair style's force computation, so fixes later in the same step, such as
``fix efield``, and computes and dumps see the new values. Only the local atoms are written; ghost atoms
keep the values LAMMPS last communicated. The callback isn't saved when the interface is pickled.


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


Multilayer models without feature exchange
------------------------------------------

Without feature exchange, every ghost atom that interacts with a local atom needs its own neighbors,
so that the model can compute that ghost's features for the next layer. This applies whenever LAMMPS
has ghost atoms: in periodic systems, even on one MPI rank, and in any system split across several
ranks. Set the ``ghostneigh_flag`` of the pair style to ``1``, and set ``comm_modify cutoff`` to at
least the number of interaction layers times the interaction cutoff, plus the neighbor skin. For
example, for two layers with a 5.5 Å cutoff and a 2.0 Å skin in LAMMPS metal units::

    pair_style mliap unified model.pt 1
    pair_coeff * * Al
    neighbor 2.0 bin
    comm_modify cutoff 13.0

With feature exchange (KOKKOS ML-IAP and HIPPYNN_COMM_FEATURES_LAMMPS), leave the ``ghostneigh_flag``
at ``0``. Running the model on a GPU doesn't by itself turn on feature exchange. If a multilayer model
sees interacting ghost atoms with neither feature exchange nor their own neighbors, HIPPYNN raises an
error instead of computing wrong forces.

For more information, see the `LAMMPS mliap documentation <lammps_mliap_docs_>`_ and
the `LAMMPS kokkos documentation <lammps_kokkos_docs_>`_

.. _lammps_mliap_docs: https://docs.lammps.org/pair_mliap.html
.. _lammps_kokkos_docs: https://docs.lammps.org/Speed_kokkos.html
