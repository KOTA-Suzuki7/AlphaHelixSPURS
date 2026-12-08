"""Verify the assignment, mask, and published Figure 2 test IDs before preprocessing."""
import csv,hashlib,json,pickle,xml.etree.ElementTree as ET
from zipfile import ZipFile

def get_source_ids(p):
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with ZipFile(p) as z:
        wb=ET.fromstring(z.read('xl/workbook.xml'))
        assert wb.findall('.//s:sheet',ns)[1].get('name')=='fig2b,c'
        sheet=ET.fromstring(z.read('xl/worksheets/sheet2.xml'))
        refs=[int(sheet.find(f".//s:c[@r='A{i}']/s:v",ns).text) for i in range(2,30)]
        ss=[]
        for _,r in ET.iterparse(z.open('xl/sharedStrings.xml'),events=('end',)):
            if r.tag.endswith('}si'):
                ss.append(''.join(v.text or '' for v in r.findall('.//s:t',ns)))
                if len(ss)>max(refs):break
    return {ss[v]+'.pdb':f'A{i}' for i,v in enumerate(refs,2)}

def verify(raw, prep, mask):
    meta=json.loads((prep/'split-verification.json').read_text())
    for key, name in [('split_sha','mega_splits.pkl'),('mask_sha','mmseq_mut_search_0.25.m8'),('figure_ids_sha','SPURS-figure2-test-ids.json')]:
        with (mask if key=='mask_sha' else raw/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=meta[key]: raise ValueError('Wrong source file: '+name)
    with (raw/'mega_splits.pkl').open('rb') as f: splits=pickle.load(f)
    assignment={str(n):s for s in ('train','val','test') for n in splits[s]}
    fig=json.loads((raw/'SPURS-figure2-test-ids.json').read_text())
    with (prep/'verified-roster.csv').open() as f:roster=list(csv.DictReader(f))
    assert len(roster)==len(assignment)==298
    assert assignment=={r['parent']:r['official_assignment'] for r in roster}
    assert fig=={r['parent']:r['published_source_data_cell'] for r in roster if r['published_source_data_cell']}
    assert set(fig)=={n for n,s in assignment.items() if s=='test'}
    return roster
