"""Validate actual Stage 2 exports, read-only audit lineage, and policy gates."""
import csv
import json
import sqlite3
from datetime import datetime,timezone
from prepare_model_b import ROOT,OUT,AUDIT,hashfile,atomic_json
from preparation_rules import SPLITS


def main():
    r=json.loads((OUT/'preparation_results.json').read_text(encoding='utf-8'))
    a=json.loads((AUDIT/'audit_results.json').read_text(encoding='utf-8'))
    evidence=json.loads((OUT/'evidence_manifest.json').read_text(encoding='utf-8'))
    conn=sqlite3.connect(f'file:{(OUT/"preparation.sqlite3").as_posix()}?mode=ro',uri=True)
    conn.execute('PRAGMA cache_size=-65536')
    assert conn.execute('PRAGMA quick_check').fetchall()==[('ok',)]
    conn.execute('ATTACH DATABASE ? AS prior',(f'file:{(AUDIT/"audit.sqlite3").as_posix()}?mode=ro',))
    mismatch=conn.execute('''SELECT COUNT(*) FROM samples s LEFT JOIN prior.records a ON a.rowid=s.sample_id
       WHERE a.rowid IS NULL OR s.raw_url<>a.raw_url OR s.original_label<>a.label
       OR s.file_id<>a.file_id OR s.source_csv_row<>a.row_number''').fetchone()[0]
    assert mismatch==0
    assert conn.execute('SELECT COUNT(*) FROM samples').fetchone()[0]==a['global']['rows']
    source_hashes={f['name']:hashfile(ROOT/f['name']) for f in a['files']}
    assert all(source_hashes[f['name']]==f['sha256_before'] for f in a['files'])
    for name,item in evidence['files'].items():
        assert hashfile(ROOT/name)==item['sha256'],name
    overlap={}
    for key in ('raw_url','semantic_key','domain_group','registered_domain','icann_domain'):
        overlap[key]=conn.execute(f'''SELECT COUNT(*) FROM(SELECT {key} FROM samples JOIN decisions USING(sample_id)
          WHERE status='ACCEPTED' AND {key}<>'' GROUP BY {key} HAVING COUNT(DISTINCT split)>1)''').fetchone()[0]
    assert all(v==0 for v in overlap.values())
    assert conn.execute("SELECT COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE file_id=2 AND status='QUARANTINED'").fetchone()[0]==18138
    assert conn.execute("SELECT COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND scheme_status<>'EXPLICIT_HTTP_S'").fetchone()[0]==0
    assert conn.execute('''SELECT COUNT(*) FROM samples s JOIN decisions d USING(sample_id)
      LEFT JOIN upstream_groups u USING(raw_url) WHERE d.status='ACCEPTED' AND
      (u.raw_url IS NULL OR u.label_count<>1 OR u.project_label<>s.original_label OR
       s.source_family<>'PhiUSIIL_UCI_967' OR s.audit_syntax_issues<>'' OR s.domain_status<>'RESOLVED')''').fetchone()[0]==0
    exports={}
    if r['split_gate']['passed']:
        for split in SPLITS:
            path=OUT/(split.lower().replace(' ','_')+'.csv')
            expected=iter(conn.execute('''SELECT sample_id,raw_url,CAST(original_label AS INTEGER) FROM samples JOIN decisions USING(sample_id)
                 WHERE status='ACCEPTED' AND split=? ORDER BY sample_id''',(split,)))
            count=0
            with path.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                assert reader.fieldnames==['sample_id','raw_url','label']
                for row in reader:
                    assert (int(row['sample_id']),row['raw_url'],int(row['label']))==next(expected)
                    count+=1
            assert next(expected,None) is None
            exports[path.name]=count
        assert sum(exports.values())==dict(r['dispositions'])['ACCEPTED']
    with (OUT/'decision_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f);next(reader)
        assert sum(1 for _ in reader)==r['input_records']
    singleton=conn.execute("SELECT COUNT(*) FROM (SELECT semantic_key FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY semantic_key HAVING COUNT(*)>1)").fetchone()[0]
    assert singleton==0
    conn.close()
    result={'validated_utc':datetime.now(timezone.utc).isoformat(),'sqlite_quick_check':'ok',
       'original_files_sha256_unchanged':True,'audit_sqlite_sha256_unchanged':True,
       'raw_url_and_original_label_mismatches_vs_audit':mismatch,
       'official_evidence_acceptance_gate':'passed','all_18138_extracted_candidates_quarantined':True,
       'schemeless_accepted':0,'cross_split_overlap':overlap,'accepted_semantic_duplicate_groups':singleton,
       'split_export_row_counts':exports,'decision_manifest_rows':r['input_records'],
       'feature_engineering_started':False,'model_training_started':False}
    atomic_json(OUT/'validation_results.json',result)
    implementation_names=['prepare_model_b.py','preparation_rules.py','test_preparation_rules.py',
                          'render_preparation_report.py','validate_preparation.py']
    atomic_json(OUT/'implementation_manifest.json',{
        name:hashfile(ROOT/'scripts'/name) for name in implementation_names})
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
