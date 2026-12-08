"""Fetch the original pinned SPURS checkpoint only when it is absent."""
import hashlib,os,shutil,subprocess,tempfile,urllib.request
from pathlib import Path
from urllib.error import URLError
SIZE=2678927823
SHA='9a1fd0e0b123dc74cc394591034288348594aa9b2f4d152ad808a24d4cd5c642'
URL='https://huggingface.co/cyclization9/SPURS/resolve/0cc7a565af8f31eb122819f95a9d16e27b3d1596/spurs/checkpoints/best.ckpt'
def checkpoint():
    folder=Path(os.environ.get('CS279_CACHE_DIR') or Path.home()/'.cache'/'cs279-helix-stability')/'checkpoints'
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(SHA+'.ckpt')
    if dest.is_file() and dest.stat().st_size==SIZE:return dest  # SPURS verifies SHA before loading.
    print('Downloading the public SPURS checkpoint (2.68 GB, first run only)...',flush=True)
    with tempfile.NamedTemporaryFile(dir=folder,prefix='spurs-',suffix='.part',delete=False) as f:
        part=Path(f.name)
    try:
        try:
            with urllib.request.urlopen(URL,timeout=90) as stream,part.open('wb') as f:
                shutil.copyfileobj(stream,f,1<<20)
        except (URLError,TimeoutError) as exc:
            curl=shutil.which('curl')
            if not curl:raise RuntimeError('Checkpoint download failed. The --offline option can refit the rules using bundled SPURS predictions.') from exc
            subprocess.run([curl,'--fail','--location','--silent','--show-error','--retry','2','--output',str(part),URL],check=True)
        with part.open('rb') as f:
            if part.stat().st_size!=SIZE or hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('The downloaded file does not match the published SPURS weights.')
        os.replace(part,dest)
    finally:
        part.unlink(missing_ok=True)
    return dest
