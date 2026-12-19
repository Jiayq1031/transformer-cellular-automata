"""Independent whole-row experiment, using the existing dedicated CA environment."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"artifacts/fullrow_baseline"
MANIFEST=ROOT/"data/manifests/split_fullrow_baseline.json"


def phase(stage):
    if (ROOT/"job.log").exists():
        shutil.copyfile(ROOT/"job.log",RUN/"job.log")
    record={"stage":stage,"updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    (RUN/"status.json").write_text(json.dumps(record)+"\n")
    print(json.dumps(record),flush=True)


def run(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    phase("tests")
    run("-m","pytest","-q",*[str(p) for p in sorted((ROOT/"tests").glob("test_ca_*.py"))])
    # Keep the original rule split and both screened 512-row pools fixed.
    shutil.copyfile(MANIFEST,RUN/"manifest.json")
    phase("smoke")
    run("-m","scripts.ca_fullrow_smoke")
    phase("training")
    run("-m","scripts.ca_fullrow_train","--manifest",MANIFEST,"--run-dir",RUN)
    phase("training_complete")
    run("-m","scripts.ca_fullrow_report",RUN)
    phase("evaluation")
    run("-m","scripts.ca_fullrow_eval",RUN/"best.pt","--manifest",MANIFEST,"--output-dir",RUN/"eval")
    phase("reporting")
    run("-m","scripts.ca_fullrow_report",RUN)
    phase("complete")


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        phase("failed")
        (RUN/"failure.txt").write_text(repr(exc)+"\n")
        raise
