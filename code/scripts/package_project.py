"""Build an allowlisted course submission and verify its extracted copy offline."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "output/COE303_FASA_submission.zip"


def verify(root):
    subprocess.run([sys.executable,"-B","code/scripts/verify.py"],cwd=root,check=True,
                   env={**os.environ, "PYTHONUTF8":"1"})


def include():
    files = {"README.md","REPORT.md","output/pdf/COE303_FASA.pdf","analysis/evidence.json",
             "docs/index.html",
             "code/requirements.txt","code/README.md","data/README.md","code/.env.example",
             "results/tb1_prompts.json","results/fasa1_prompts.json","results/mnl1_notebooks.json",
             "results/review/split.json","results/review/deep_dive_summary.json"}
    files.update(f"analysis/{name}.svg" for name in ("paired","roles","online","replay","recoverability"))
    files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/"code").rglob("*.py")
                 if p.relative_to(ROOT/"code").parts[0] in {
                     "common","eval","failure_attribution","mas","tasks","scripts","tests",
                     "baseline_errorprobe","baseline_maas","baseline_mnl","baseline_textual_bp"} and not p.is_symlink())
    for name in ("repair","editor","stream","matched","errorprobe","recoverability"):
        files.add(f"results/review/{name}.jsonl")
        files.add(f"results/review/{name}_summary.json")
    for name in ("chain100","chain50_lossy","tb1","maas60","fasa1","mnl1","power1","mnlB_power","ctl"):
        files.add(f"results/{name}_summary.json")
    for name in ("chain100","chain50_lossy"):
        for cond in ("baseline","adapted"):
            files.add(f"results/traces/{name}_{cond}.jsonl")
        for cond in ("llm_log","single_agent","step_by_step"):
            files.add(f"results/attributions/{name}_{cond}.jsonl")
    for run in ("maas60_supernet","maas60_uniform","tb1_before","tb1_after"):
        files.add(f"results/traces/{run}.jsonl")
    for seed in (99,202,303):
        files.add(f"results/power1_seed{seed}_outcomes.jsonl")
        for arm in ("A","A2","B","NEG","NEG_SOFT","ORACLE"):
            files.add(f"results/controls/ctl_seed{seed}_{arm}.jsonl")
    for seed in (501,502,503):
        files.add(f"results/mnlB_power_seed{seed}_outcomes.jsonl")
    return sorted(files)


def main():
    verify(ROOT)
    TARGET.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="COE303-", dir=TARGET.parent) as temp:
        stage=Path(temp)
        contents={}
        for name in include():
            path=ROOT/name
            if not path.resolve().is_relative_to(ROOT) or path.is_symlink() or name.endswith(".env"):
                raise ValueError(f"Unsafe path {name}")
            raw=path.read_bytes()
            if not name.endswith(".pdf"):
                if re.search(rb"(sk-[A-Za-z0-9_-]{20,}|Bearer [A-Za-z0-9_-]{20,})",raw):
                    raise ValueError(f"Possible credential in {name}")
                if name.endswith(".jsonl"):
                    for line in raw.decode("utf8").splitlines():
                        if line:
                            json.loads(line)
            contents[name]=raw
        data="data/hotpot_validation.parquet"
        columns=["id","question","answer","type","level"]
        subset=pq.read_table(ROOT/data,columns=columns).replace_schema_metadata(None)
        pq.write_table(subset, stage/"data.parquet")
        contents[data]=(stage/"data.parquet").read_bytes()
        contents["SHA256SUMS.txt"]="".join(sha256(contents[n]).hexdigest()+"  "+n+"\n"
                                            for n in sorted(contents)).encode()
        packed=stage/"submission.zip"
        with ZipFile(packed,"w") as out:
            for name in sorted(contents):
                entry=ZipInfo("COE303/"+name, date_time=(2026,12,18,0,0,0))
                out.writestr(entry,contents[name],compress_type=ZIP_DEFLATED,compresslevel=8)
        with ZipFile(packed) as check:
            if check.testzip() is not None:
                raise ValueError("Archive CRC failure")
            check.extractall(stage)
        verify(stage/"COE303")
        packed.replace(TARGET)
    print(f"Verified {len(contents)} files in {TARGET.name} ({TARGET.stat().st_size} bytes)")


if __name__=="__main__":
    main()
