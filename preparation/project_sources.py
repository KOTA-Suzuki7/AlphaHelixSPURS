"""Extract the four assay columns and 28 workbook cells the analysis uses, without dropping any assay rows."""
import csv,hashlib,io,json,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from splits import get_source_ids
ASSAY='Processed_K50_dG_datasets/Tsuboyama2023_Dataset2_Dataset3_20230416.csv'
COLUMNS=('WT_name','mut_type','aa_seq','ddG_ML')
def main(original,out):
    out.mkdir(parents=True,exist_ok=True);dest=out/'MegaScale-analysis-columns.zip'
    with ZipFile(original/'MegaScale-Dataset2-Dataset3.zip') as z, z.open(ASSAY) as src, ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=6) as small:
        with small.open(ASSAY,'w') as dst,io.TextIOWrapper(dst,encoding='utf-8',newline='') as outcsv:
            reader=csv.reader(io.TextIOWrapper(src,encoding='utf-8',newline=''));header=next(reader)
            ix=[header.index(c) for c in COLUMNS]
            writer=csv.writer(outcsv,lineterminator='\n');writer.writerow(COLUMNS)
            count=0
            for row in reader:writer.writerow([row[i] for i in ix]);count+=1
    source=original/'SPURS-source-data.xlsx'
    with source.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='a04e9f64e7cd88043d97ce0b39368d32d3a9f20332d9fac0ea2ce751e24ea102'
    (out/'SPURS-figure2-test-ids.json').write_text(json.dumps(get_source_ids(source),sort_keys=True,indent=2)+'\n')
    print(count,'original assay rows preserved in',dest)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
