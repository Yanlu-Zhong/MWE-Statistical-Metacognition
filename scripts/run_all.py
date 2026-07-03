import subprocess, sys
for script in ["01_validate_dataset.py", "02_descriptive_stats.py", "03_build_ml_features.py", "04_ml_baseline_predict_ratings.py", "05_make_figures.py"]:
    print(f"\n=== {script} ===")
    subprocess.check_call([sys.executable, f"scripts/{script}"])
