"""M4: automated robustness testing.

Turns the M1 (perturbation benchmark + SPSA), M2 (confidence calibration) and M3 (bounding-box
stability) evaluations into one run: orchestrate the steps, aggregate their outputs, apply a
deployment gate, write a report, log it to MLflow and export a summary for Prometheus/Grafana.

Run:  python -m wheat_mlops.robustness_suite run      (see robustness_suite.yaml)
"""
