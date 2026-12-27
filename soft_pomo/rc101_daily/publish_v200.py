"""Publish verified V200 artifacts from a dedicated detached Git worktree."""
from pathlib import Path
import hashlib, json, os, re, shutil, subprocess, sys, time, traceback, zipfile
from filelock import FileLock
from queue_v200 import QUEUE, BASE, RUNS, LABELS, ROOT, validate, read

BRANCH='rc101-daily-cv02-20261221'
DEST=Path('benchmarks/rc101_daily/v200_s46')
def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args],text=True,timeout=600,
        env=dict(os.environ,GIT_TERMINAL_PROMPT='0')).strip()
def check(data):
    if re.search(rb'(?i)sk-or-|sk-[a-z0-9_-]{24,}|gh[pousr]_[a-zA-Z0-9]{20,}|github_pat_|bearer\s+\S+|-----BEGIN .*PRIVATE KEY|"(?:api[_-]?key|authorization|password|access_token|secret)"\s*:',data):
        raise ValueError('Possible secret')
    for key in ('OPENROUTER_API_KEY','OPENAI_API_KEY','GITHUB_TOKEN','GH_TOKEN'):
        value=os.environ.get(key)
        if value and value.encode() in data: raise ValueError('Credential detected')
def copy(src,dst):
    data=src.read_bytes()
    check(data)
    if src.suffix=='.pt':
        with zipfile.ZipFile(src) as z:
            for key in z.namelist():check(z.read(key))
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and dst.read_bytes()!=data: raise ValueError('Existing artifact differs: '+dst.name)
    if not dst.exists(): dst.write_bytes(data)
def archive(src,dst,pattern):
    paths=sorted(src.rglob(pattern))
    if not paths: raise ValueError(str(src))
    tmp=dst.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in paths:
            data=f.read_bytes()
            check(data)
            z.writestr(zipfile.ZipInfo(f.relative_to(src).as_posix()),data,compress_type=zipfile.ZIP_DEFLATED)
    if tmp.stat().st_size>95_000_000: raise ValueError('Archive size')
    tmp.replace(dst)
def package(label,repo):
    validate(label)
    src=RUNS/label
    dst=repo/DEST/(label+'_K10')
    dst.mkdir(parents=True,exist_ok=True)
    for rel in ('checkpoint.pt','test80/results.json','train_greedy.json'):
        copy(src/rel,dst/rel)
    for filename in ('experiment.json','config.json','complete.json'):
        obj=read(src/filename)
        p=obj.get('protocol',obj)
        for k in ('out','train_dataset'): p.pop(k,None)
        data=json.dumps(obj,indent=2).encode()
        check(data)
        (dst/filename).write_bytes(data)
    archive(src/'epochs',dst/'epochs.zip','*.json')
    archive(src/'tracking_test',dst/'tracking_test.zip','*.parquet')
    if label!='Pure5':
        late=10 if label=='B10' else 5
        cache=BASE/f'cache_{late}'
        split=read(cache/'split.json')
        files=[cache/'train_cache'/(row['name']+'.json') for row in split['train']]
        assert hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()==read(src/'experiment.json')['confidence_cache']
        for f in files+[cache/k for k in ('groups.json','split.json','verified.json')]:
            copy(f,dst/'cache'/f.relative_to(cache))
        archive(src/'test80/instances',dst/'test80/instances.zip','*.json')
    return dst.relative_to(repo).as_posix()

def publish(label,repo):
    if git(repo,'branch','--show-current') or git(repo,'diff','--cached','--name-only'):
        raise ValueError('Use a clean dedicated detached exporter')
    rel=package(label,repo)
    git(repo,'add','-f','--',rel)
    if git(repo,'diff','--cached','--name-only'):
        git(repo,'-c','user.name=VRPTW results export','-c','user.email=results@localhost',
            'commit','-m',f'Publish verified RC101 V200 K10 {label} checkpoint, logs and Test80')
    git(repo,'fetch','origin',BRANCH)
    git(repo,'rebase','FETCH_HEAD')
    git(repo,'push','origin','HEAD:refs/heads/'+BRANCH)
    head=git(repo,'rev-parse','HEAD')
    git(repo,'fetch','origin',BRANCH)
    git(repo,'merge-base','--is-ancestor',head,'FETCH_HEAD')
    assert git(repo,'rev-parse','HEAD:'+rel)==git(repo,'rev-parse','FETCH_HEAD:'+rel)
    (QUEUE/f'{label}.published').write_text(head)
    print(time.ctime(),label,head,flush=True)
def main(repo):
    print('Awaiting verified V200 Test80',LABELS,flush=True)
    with FileLock(str(QUEUE/'publisher.lock'),timeout=0):
        while not all((QUEUE/f'{j}.published').exists() for j in LABELS):
            for j in LABELS:
                if not (QUEUE/f'{j}.done').exists() or (QUEUE/f'{j}.published').exists(): continue
                try:publish(j,repo)
                except Exception:traceback.print_exc()
            time.sleep(300)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
