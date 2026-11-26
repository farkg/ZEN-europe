from pathlib import Path
from zen_europe.model_creator import create_model
import os

repo_root = Path(__file__).resolve().parents[2]

os.chdir(repo_root)

model = create_model(
    config=repo_root / "tests" / "configs" / "zen_europe_biomass_test_config.yaml",
    write=True,
)