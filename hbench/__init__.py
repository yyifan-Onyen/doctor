"""hbench: local MAQuE and HealthBench runners with every model behind an OpenAI-compatible endpoint.

See hbench/README.md. Third-party code under hbench/vendor/ is copied (not imported) from MAQuE (Apache-2.0)
and openai/simple-evals (MIT); see hbench/NOTICE.
"""
import os

# The copied MAQuE evaluators draw tqdm progress bars per case; tqdm reads TQDM_* when it is imported.
os.environ.setdefault("TQDM_DISABLE", "1")

__version__ = "0.1.0"
