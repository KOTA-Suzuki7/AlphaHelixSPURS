"""Recreate structural features, run pretrained SPURS, then train and evaluate the correction."""
import os,sys,time,gzip,shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from preparation import splits,prepare_inputs
from analysis import experiment

def run(out):
    start=time.perf_counter()
    raw=ROOT/'raw'; prep=ROOT/'preparation'; out.mkdir(parents=True,exist_ok=True)
    processed=out/'processed-inputs'
    print('Checking published split assignments and annotating all 298 parent structures...',flush=True)
    with TemporaryDirectory(prefix='cs279-scans-') as tmp:
        work=Path(tmp);pdb=work/'pdb';scans=work/'predictions'
        mask=work/'mmseq_mut_search_0.25.m8'
        with gzip.open(raw/(mask.name+'.gz'),'rb') as src,mask.open('wb') as dst:shutil.copyfileobj(src,dst)
        roster=splits.verify(raw,prep,mask)
        parents=prepare_inputs.prepare_structures(roster,raw/'AlphaFold_model_PDBs.zip',pdb,processed)
        print(f'Running pretrained SPURS on {len(parents)} helix-containing proteins, using CPU.',flush=True)
        tick=time.perf_counter()
        from preparation.checkpoint import checkpoint
        weights=checkpoint()
        tick=time.perf_counter()
        from preparation import score_spurs
        score_spurs.main(SimpleNamespace(config=prep/'spurs-single-mutation.yaml',checkpoint=weights,structures=pdb,out=scans,parents=processed/'parents.csv'))
        secs=time.perf_counter()-tick
        prepare_inputs.pack_scores(parents,scans,processed)
        print('Rebuilding split assay tables and verifying the published homology filter...',flush=True)
        prepare_inputs.prepare_assays(parents,roster,mask,raw/'MegaScale-analysis-columns.zip',processed)
    experiment.main(processed,out)
    print(f'SPURS took {secs:.1f} seconds. Full experiment took {time.perf_counter()-start:.1f} seconds.\nResults saved to {out}',flush=True)

if __name__=='__main__':run(Path(sys.argv[1]).resolve())
