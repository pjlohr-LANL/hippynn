# FSSH@MLIP predictors

The FSSH drivers in `../` add this directory's `src/` to the import path.
Keep the predictor directory and its sibling [training scripts](../../training/) together
when moving the example.

## What the drivers import from here
- `hiphop_predictor_v3.HiphopPredictorV3` — v3-capable predictor (auto-detects the GAP node; runs v2
  too); used by `hippynn_fssh.py` (the joint / single-model path).
- `modelb_composed_predictor.ModelBComposedPredictor` — the composed A→B predictor (frozen E+F Model A
  + decoupled NACR Model B); used by `hippynn_fssh_composed.py`.
- Supporting inference/helper modules: `hiphop_predictor.py`, `multistate_ef_inference_hiphop.py`,
  `multistate_ef_nacr_inference_hiphop.py`, plus data/test utilities (`generate_gdv_data.py`,
  `iid_nact_rval.py`, `ood_nact_bvj.py`, `smoke_v3_joint.py`).

## Checkpoint compatibility

The top-level names `direct_nacr_head`, `direct_nacr_head_v2`, `direct_nacr_head_v3`, and
`unified_training` still resolve from `src/`. These small compatibility modules import
the implementations in `../../training/`. That directory also supplies
`joint_state_nacr_loss` when loading a model trained with a joint phase loss.
The FSSH driver exposes the original training symbols such as `DataDumper` in
`__main__` before loading older models.

The v3 head combines the two edge vectors before the antisymmetric scatter.
The order of floating-point additions can therefore differ from the original
predictor. Each term keeps its own coefficients, radial basis and learned weights.
