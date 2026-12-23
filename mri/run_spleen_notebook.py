"""Run MONAI's spleen notebook as supplied, from top to bottom, and save the executed copy.

Only two things are touched, neither affecting the method:
  * num_workers=4 -> 0. On Windows each worker is a new process that receives a full copy of the
    cached scans every epoch, which does not fit in this laptop's memory.
  * the data folder is set, so the dataset is not downloaded twice.
"""
import os
import re
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
os.environ["MONAI_DATA_DIRECTORY"] = str(ROOT.parent / "data" / "spleen")
# the notebook's "!python ... || pip install" lines must see this environment, not the system Python
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]


class Client(NotebookClient):
    def output(self, outs, msg, display_id, cell_index):       # show progress while it runs
        for m in re.findall(r"(epoch \d+ average loss.*|.*mean dice.*|Metric on.*|train completed.*)",
                            msg["content"].get("text", "")):
            print(m, flush=True)
        return super().output(outs, msg, display_id, cell_index)


nb = nbformat.read(ROOT.parent / "spleen_segmentation_3d.ipynb", as_version=4)
for c in nb.cells:
    if c.cell_type == "code":
        c.source = c.source.replace("num_workers=4", "num_workers=0")
out = ROOT / "results" / "mri" / "spleen_executed.ipynb"
try:
    Client(nb, timeout=None, kernel_name="python3",
           resources={"metadata": {"path": str(ROOT.parent / "data" / "spleen")}}).execute()
finally:
    nbformat.write(nb, out)
