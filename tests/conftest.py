import sys
from pathlib import Path

# Run the tests against src/ even without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
