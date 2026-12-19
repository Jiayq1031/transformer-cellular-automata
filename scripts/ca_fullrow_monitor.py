"""Copy outputs from this single experiment after training and evaluation."""
import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

OPENSSH = Path(os.environ["WINDIR"]) / "System32/OpenSSH" if os.name == "nt" else None
SSH = str(OPENSSH / "ssh.exe") if OPENSSH else "ssh"
SCP = str(OPENSSH / "scp.exe") if OPENSSH else "scp"


def copy_results(host, remote, local):
    subprocess.run([SCP,"-r",f"{host}:{remote}/artifacts/fullrow_baseline",str(local)],check=True)
    subprocess.run([SCP,f"{host}:{remote}/job.log",str(local)],check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="SSH host or alias")
    parser.add_argument("remote", help="Absolute project directory on the remote machine")
    parser.add_argument("--local", type=Path, required=True, help="Local backup directory")
    args = parser.parse_args()
    args.local.mkdir(parents=True, exist_ok=True)
    status_path = shlex.quote(args.remote.rstrip("/") + "/artifacts/fullrow_baseline/status.json")
    previous=None
    copied=False
    while True:
        result=subprocess.run([SSH,"-o","BatchMode=yes","-o","ConnectTimeout=10",args.host,f"cat -- {status_path}"],capture_output=True,text=True)
        if result.returncode:
            time.sleep(60)
            continue
        status=json.loads(result.stdout)
        (args.local/"remote_status.json").write_text(json.dumps(status,indent=2)+"\n")
        stage=status["stage"]
        if stage!=previous:
            print(json.dumps(status),flush=True)
            previous=stage
        if not copied and stage in {"training_complete","evaluation","reporting","complete"}:
            copy_results(args.host, args.remote, args.local)
            copied=True
            print("Training checkpoint and logs copied locally",flush=True)
        if stage in {"complete","failed"}:
            copy_results(args.host, args.remote, args.local)
            print(f"Final results copied locally: {stage}",flush=True)
            break
        time.sleep(60)


if __name__=="__main__":
    main()
