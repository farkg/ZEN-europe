"""Run existing carbon/population regression and the current biomass tests.

Put this file and test_spatial_biomass_regression.py in tests/manual.
The existing test_population_carbon.py remains unchanged.
"""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def main():
    for filename in ["test_population_carbon.py", "test_spatial_biomass_regression.py"]:
        path = HERE / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required test file is missing: {path}")
        print(f"\nRunning {filename}", flush=True)
        subprocess.run([sys.executable, "-u", str(path)], cwd=REPO_ROOT, check=True)
    print("\nBoth regression suites passed.", flush=True)


if __name__ == "__main__":
    main()
