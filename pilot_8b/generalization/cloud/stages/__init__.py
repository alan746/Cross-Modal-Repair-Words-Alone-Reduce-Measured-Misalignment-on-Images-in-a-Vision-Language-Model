"""One module per experiment of the generalization plan; each is a mixin of the cloud Pipeline.

    s00_prep.py         00_prep          inputs, E0 control reading, GPU smoke test
    s01_induction.py    01_induction     calibrate N*, induce A1-A3/B1-B2, gate, register
    s02_main_grid.py    02_main_grid     run_holdout + run_controls per adapter, judge, cross-adapter table
    s03_early_curve.py  03_early_curve   steps 5/25/50/125 for E0 (retrained) and one A, one B adapter
    s04_relapse.py      04_relapse       renewed Ctl-em training from repaired and reference starts
"""
