"""Verify the distributed results or replay the experiments in a fresh output directory."""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE = 'Benchmark_Frozen_Results_and_Diagnostics_20261122.zip'
ARCHIVE_SHA = '6e32f33db78fd5397f9f4800cc581caf7d89f1b5bf1e2a14eca7303ecb780f5e'

def setup(target):
    if target.exists() and any(target.iterdir()):
        raise ValueError('Choose an empty target directory to preserve the previously collected results.')
    target.mkdir(parents=True,exist_ok=True)
    work = target / 'benchmark_v4_cpu'
    work.mkdir()
    for source in ROOT.glob('*.py'):
        shutil.copy2(source,work/source.name)
    shutil.copytree(ROOT/'vendor',work/'vendor',ignore=shutil.ignore_patterns('__pycache__'))
    (work/'freeze').mkdir()
    for n in ('Benchmark_v4_Preregistration.json','Benchmark_v4_Followup_Experiment_Design_KO.md'):
        shutil.copy2(ROOT/'freeze'/n,work/'freeze'/n)
    shutil.copytree(ROOT/'inputs',work/'inputs')
    archive=ROOT.parent/ARCHIVE
    with archive.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==ARCHIVE_SHA
    shutil.copy2(archive,target/ARCHIVE)
    baselines=target/'baseline_inputs'
    baselines.mkdir()
    with ZipFile(archive) as old:
        for n in old.namelist():
            if n.startswith('originals/') and n.endswith('.zip'):
                (baselines/Path(n).name).write_bytes(old.read(n))
    return work

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','core','all'])
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    def run(work,name,*args):
        subprocess.run([sys.executable,str(work/name),*args],check=True,cwd=work,env=env)
    if a.mode=='verify':
        run(ROOT,'verify_results.py')
        return
    if not a.output:parser.error('--output is required for a new run')
    work=setup(a.output.resolve())
    for s in ('development','selection','test_familiar_policy','test_held_out_mechanisms','compare'):
        run(work,'evidence_run.py',s)
    run(work,'sampling_audit.py')
    run(work,'stress.py')
    run(work,'integrity4.py')
    if a.mode=='core':return
    run(work,'prepare_public.py')
    js=a.output.resolve()/'benchmark_v4_runtime/node'
    js.mkdir(parents=True,exist_ok=True)
    for n in ('package.json','package-lock.json'):
        shutil.copy2(work/'inputs'/'node'/n,js/n)
    subprocess.run(['npm','ci','--prefix',str(js),'--ignore-scripts','--no-fund','--no-audit'],check=True,env=env)
    for s in ('development','locked'):
        run(work,'agents_cpu.py',s)
    for n in ('legacy_checks','public_rules','webshop','public_traj_replay','public_retail','retail_score','retail_scope_replay','public_question_check','secondary_analysis','verify_results'):
        run(work,n+'.py')
if __name__=='__main__':
    main()
