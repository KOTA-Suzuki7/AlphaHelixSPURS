"""Build portable structural annotations, score tables, and verified assay subsets from source inputs."""
import  csv, gzip, itertools, json, math, re
from pathlib import Path
from zipfile import ZipFile
from io import TextIOWrapper
import numpy as np
import mdtraj as md
from Bio.Data.PDBData import residue_sasa_scales

AA = 'ACDEFGHIKLMNPQRSTVWY'
MUT = re.compile(f'([{AA}])(\\d+)([{AA}])')
ASSAYS = 'Processed_K50_dG_datasets/Tsuboyama2023_Dataset2_Dataset3_20230416.csv'

def annotations(path):
    whole=md.load(str(path)); heavy=whole.atom_slice(whole.top.select('element != H'))
    res=list(heavy.top.residues); seq=''.join(r.code for r in res)
    assert heavy.top.n_chains==1 and set(seq)<=set(AA)
    helix=''.join(md.compute_dssp(whole,simplified=False)[0])
    if 'HHHH' not in helix: return seq,helix,None
    scale=np.array([residue_sasa_scales['Wilke'][r.name] for r in res])
    # Preserve the original feature definitions. Interior accessibility uses all parent
    # atoms; the other four rules use heavy atoms only.
    area=md.shrake_rupley(whole,mode='residue',n_sphere_points=960)[0]
    interior=[i for i in range(2,len(seq)-2) if helix[i-2:i+3]=='HHHHH' and 100*area[i]>=.4*scale[i]]
    ss=md.compute_dssp(heavy,simplified=False)[0]
    harea=md.shrake_rupley(heavy,mode='residue',n_sphere_points=960)[0]
    rsa=[100*harea[i]/scale[i] for i in range(len(seq))]
    idx,phi=md.compute_phi(heavy); pos={heavy.top.atom(int(q[1])).residue.index for q,v in zip(idx,phi[0]) if v>0}
    owner=np.array([a.residue.index for a in heavy.top.atoms]); xyz=heavy.xyz[0]*10
    packed=[]; cap=[]; exit_gly=[]; charge={}
    for ishelix,grp in itertools.groupby(range(len(seq)),key=lambda i:ss[i]=='H'):
        run=list(grp)
        if not ishelix or len(run)<4:continue
        first,last=run[0],run[-1]
        if first and ss[first-1] in (' ','T','S','C'):cap.append(first-1)
        for i in range(last+1,min(last+3,len(seq))):
            if ss[i] in ('H','G','I'):break
            if seq[i]=='G' and i in pos:exit_gly.append(i)
        for i in run:
            side=[a.index for a in res[i].atoms if a.name not in ('N','CA','C','O','OXT')]
            if side and rsa[i]<=.2:
                ds=np.sum((xyz[side,None,:]-xyz[None,:,:])**2,axis=2)
                hits=np.flatnonzero(np.any(ds<=4.5**2,axis=0))
                if len({owner[a] for a in hits if abs(owner[a]-i)>2})>=2:packed.append(i)
            if rsa[i]<.4 or seq[i] in 'DEKRPGH':continue
            for j in (i-4,i+4):
                if not first<=j<=last or rsa[j]<.4 or seq[j] not in 'DEKR':continue
                a,b=(next(t.index for t in res[k].atoms if t.name=='CB') for k in (i,j))
                if np.linalg.norm(xyz[a]-xyz[b])<=9:
                    charge.setdefault(i,set()).update('DE' if seq[j] in 'KR' else 'KR')
    return seq,helix,dict(packed=packed,cap=cap,exit_gly=exit_gly,charge={i:''.join(sorted(v)) for i,v in charge.items()},interior=interior)

def prepare_structures(roster, archive, directory, out):
    parents=[]; meta={}
    directory.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    with ZipFile(archive) as z:
        for r in roster:
            n=r['parent']
            if Path(n).name!=n:raise ValueError('Invalid parent structure name')
            p=directory/n; p.write_bytes(z.read('AlphaFold_model_PDBs/'+n))
            seq,ss,info=annotations(p)
            assert ('HHHH' in ss)==bool(int(r['has_four_residue_alpha_helix']))
            if info is None:continue
            assert len(info['interior'])==int(r['exposed_interior_sites'])
            parents.append(dict(parent=n,split=r['official_assignment'],spurs_filter=r['spurs_after_homology_filter'],sequence=seq,dssp=ss))
            meta[n]=info
    with (out/'parents.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=parents[0]);w.writeheader();w.writerows(parents)
    with gzip.open(out/'structure-annotations.json.gz','wt') as f:json.dump(meta,f,separators=(',',':'))
    return parents

def pack_scores(parents, scans, out):
    with gzip.open(out/'spurs.csv.gz','wt',newline='') as fo:
        w=csv.writer(fo);w.writerow(['parent','edit','raw_spurs'])
        for r in parents:
            n=r['parent'];seq=r['sequence'];seen=set()
            for line in (scans/(Path(n).stem+'_pred_mask.txt')).read_text().splitlines():
                e,v=line.split()
                assert math.isfinite(float(v)) and e not in seen
                seen.add(e);w.writerow([n,e,v])
            assert seen=={f'{old}{i}{new}' for i,old in enumerate(seq,1) for new in AA if new!=old}

def prepare_assays(parents, roster, mask, assay, out):
    control={r['parent']:(r['sequence'],r['split']) for r in parents}
    assignments={r['parent']:r['official_assignment'] for r in roster}
    labels={s:{} for s in ('train','val','test')}
    with mask.open() as f:excluded={int(line.split('\t')[1]) for line in f if line.strip()}
    retained=set();row_index=-1
    with ZipFile(assay) as z,z.open(ASSAYS) as f:
        for row in csv.DictReader(TextIOWrapper(f)):
            n=row['WT_name'];e=row['mut_type']
            if row['ddG_ML']!='-' and not any(v in e for v in ('ins','del',':')):
                row_index+=1
                if e=='wt' and n in assignments and (assignments[n]=='test' or row_index not in excluded):retained.add(n)
            if n not in control:continue
            m=MUT.fullmatch(e)
            if not m:continue
            old,i,new=m.groups();i=int(i)-1;seq,split=control[n]
            if old==new or not 0<=i<len(seq) or seq[i]!=old or row['aa_seq']!=seq[:i]+new+seq[i+1:]:continue
            try:v=float(row['ddG_ML'])
            except ValueError:continue
            if not math.isfinite(v):continue
            assert (n,e) not in labels[split] or labels[split][n,e]==v
            labels[split][n,e]=v
    assert retained=={r['parent'] for r in roster if r['spurs_after_homology_filter']=='retained'}
    for split,rows in labels.items():
        with gzip.open(out/(split+'-measurements.csv.gz'),'wt',newline='') as f:
            w=csv.writer(f);w.writerow(['parent','edit','ddG_ML']);w.writerows((n,e,v) for (n,e),v in rows.items())
    tests=sum(r['split']=='test' for r in parents)
    # Pre-draw only protein indices, independently of any scores or measurements.
    draws=np.random.default_rng(279).integers(tests,size=(10000,tests)).astype('uint8')
    with gzip.open(out/'bootstrap-protein-indices.bin.gz','wb') as f:f.write(draws.tobytes())
    print('Proteins:',len(parents),'Measurements:',{k:len(v) for k,v in labels.items()})

