"""Root conftest to ensure src is importable."""
import sys
from pathlib import Path

# Add the project root to Python path so 'src' is importable
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
