"""One-command launcher. Keep dependencies private to this experiment."""
import hashlib,os,platform,shutil,subprocess,sys,venv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REQ=ROOT/'requirements.txt'
def binpath(directory,name):
    return directory/('Scripts' if os.name=='nt' else 'bin')/(name+('.exe' if os.name=='nt' else ''))
def launch(out,offline=False):
    if offline:
        from analysis import experiment
        print('Offline refit using bundled validated SPURS predictions. SPURS inference is skipped.',flush=True)
        return experiment.main(ROOT/'data',out)
    env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    # A matching environment can work completely offline, including on the first run.
    probe="""from importlib.metadata import version
import pathlib,sys
from importlib.metadata import PackageNotFoundError
try:
 ok=all(version(n).split('+')[0]==v for n,v in (line.split('==') for line in pathlib.Path(sys.argv[1]).read_text().splitlines() if line.strip()))
except PackageNotFoundError:ok=False
sys.exit(0 if ok else 1)
"""
    def ready(p):
        return Path(p).is_file() and subprocess.run([str(p),'-c',probe,str(REQ)],env=env).returncode==0
    py=sys.executable
    if sys.version_info[:2]!=(3,12) or not ready(py):
        cache=Path(os.environ.get('CS279_CACHE_DIR') or (Path.home()/'.cache'/'cs279-helix-stability'))
        cache.mkdir(parents=True,exist_ok=True)
        envdir=cache/('python312-'+platform.machine()+'-'+hashlib.sha256(REQ.read_bytes()).hexdigest()[:12])
        py=binpath(envdir,'python')
        if not ready(py):
            print('Setting up the Python software. The structures and assay measurements are included. Model weights are downloaded once.',flush=True)
            uv=shutil.which('uv') or binpath(cache/'bootstrap','uv')
            if not Path(uv).is_file():
                venv.EnvBuilder(with_pip=True).create(str(cache/'bootstrap'))
                subprocess.run([str(binpath(cache/'bootstrap','python')),'-m','pip','install','uv==0.8.18'],check=True,env=env)
            base=sys.executable if sys.version_info[:2]==(3,12) else '3.12'
            if not py.is_file():
                subprocess.run([str(uv),'venv','--python',base,str(envdir)],check=True,env=env)
            args=[str(uv),'pip','install','--python',str(py),'-r',str(REQ)]
            if sys.platform.startswith('linux'):args+=['--torch-backend','cpu']
            subprocess.run(args,check=True,env=env)
            if not ready(py):raise RuntimeError('Could not prepare the pinned Python environment.')
    subprocess.run([str(py),str(ROOT/'worker.py'),str(out)],env=env,check=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('out',nargs='?',type=Path)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    launch(args.out.resolve() if args.out else ROOT/'runs'/('offline' if args.offline else 'full'),args.offline)
