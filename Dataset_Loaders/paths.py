"""Find the AIDE dataset folder, whatever its capitalisation."""
import os


def dataset_root():
    """Return AIDE_ROOT if set, else AIDE_Dataset or AIDE_dataset, whichever exists."""
    if os.environ.get("AIDE_ROOT"):
        return os.environ["AIDE_ROOT"]
    for name in ("AIDE_Dataset", "AIDE_dataset"):
        if os.path.isdir(name):
            return name
    return "AIDE_Dataset"


def resolve(path):
    """Replace the dataset folder at the start of a path from the split CSV files."""
    first, _, rest = path.partition("/")
    return os.path.join(dataset_root(), rest) if first.lower() == "aide_dataset" else path
