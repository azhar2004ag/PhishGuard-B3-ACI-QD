"""Resumable Model B preparation from the existing read-only audit.

No network access, URL requests, synthetic rows, feature fitting or model training.
Use --import-only while official evidence is still being acquired.
"""
import argparse
import csv
import hashlib
import io
import json
import sqlite3
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from preparation_rules import PublicSuffixList, url_keys, split_for, SPLITS, SEED

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'artifacts/audit_stage1'
OUT = ROOT / 'artifacts/data_preparation/model_b'
EVIDENCE = OUT / 'evidence'


def hashfile(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def state(db, key, value=None):
    if value is None:
        row = db.execute('SELECT value FROM checkpoint WHERE key=?',(key,)).fetchone()
        return json.loads(row[0]) if row else None
    db.execute('INSERT OR REPLACE INTO checkpoint VALUES (?,?)',(key,json.dumps(value)))


def family(source):
    if source in ('PhiUSIIL','UCI_PhiUSIIL'):
        return 'PhiUSIIL_UCI_967'
    if 'phreshphish' in source.lower():
        return 'PhreshPhish'
    return source


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    r = json.loads((AUDIT/'audit_results.json').read_text(encoding='utf-8'))
    db=sqlite3.connect(OUT/'preparation.sqlite3')
    db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
    PRAGMA temp_store=FILE; PRAGMA cache_size=-65536;
    CREATE TABLE IF NOT EXISTS checkpoint(key TEXT PRIMARY KEY,value TEXT);
    CREATE TABLE IF NOT EXISTS samples(
      sample_id INTEGER PRIMARY KEY,file_id INTEGER,source_csv_row INTEGER,
      raw_url TEXT NOT NULL, original_label TEXT, source_name TEXT,source_family TEXT,
      original_source_label TEXT,source_record_id TEXT,source_date_raw TEXT,
      date_verified INTEGER NOT NULL DEFAULT 0,original_metadata_json TEXT,
      audit_syntax_issues TEXT, scheme_status TEXT,host TEXT,registered_domain TEXT,
      icann_domain TEXT,domain_group TEXT,semantic_key TEXT,domain_status TEXT);
    CREATE TABLE IF NOT EXISTS upstream(
      row_id INTEGER PRIMARY KEY, raw_url TEXT, original_label TEXT, project_label TEXT);
    CREATE TABLE IF NOT EXISTS decisions(
      sample_id INTEGER PRIMARY KEY,status TEXT,primary_reason TEXT,
      evidence_status TEXT,upstream_label TEXT,split TEXT);
    ''')
    fingerprint = {'version':'B3-ACI-QD-stage2-v1', 'seed':SEED,
        'audit_results_sha256':hashfile(AUDIT/'audit_results.json'),
        'psl_sha256':hashfile(EVIDENCE/'public_suffix_list.dat'),
        'source_sha256':{f['name']:f['sha256_before'] for f in r['files']},
        'label_policy':'USER_APPROVED_OFFICIAL_RESEARCH_EXACT_URL_AND_LABEL',
        'extracted_candidates_always_quarantined':True}
    old=state(db,'fingerprint')
    if old and old!=fingerprint:
        raise RuntimeError('Inputs or policy changed. Preserve this run; create a new run directory.')
    state(db,'fingerprint',fingerprint)
    db.commit()
    atomic_json(OUT/'run_config.json',fingerprint)
    return db,r


def ingest(db,r):
    psl=PublicSuffixList(EVIDENCE/'public_suffix_list.dat')
    audit=sqlite3.connect(f'file:{(AUDIT/"audit.sqlite3").as_posix()}?mode=ro',uri=True)
    offset=0
    for f in r['files']:
        fid=f['file_id']; last=state(db,f'file_{fid}_last_row') or 1
        if last==f['rows']+1:
            print(f'Skipping completed metadata/key import: {f["name"]}',flush=True)
            offset+=f['rows']; continue
        assert hashfile(ROOT/f['name'])==f['sha256_before'], 'Original differs from audited version'
        print(f'Importing metadata and preparation keys: {f["name"]}, after CSV row {last}',flush=True)
        audited=iter(audit.execute('''SELECT rowid,file_id,row_number,raw_url,label,syntax_issues
            FROM records WHERE rowid>? AND rowid<=? ORDER BY rowid''',
            (offset+last-1,offset+f['rows'])))
        batch=[]
        with (ROOT/f['name']).open(encoding='utf-8-sig',newline='') as src:
            for rownum,row in enumerate(csv.DictReader(src),2):
                if rownum<=last: continue
                ar=next(audited)
                assert (ar[1],ar[2],ar[3],ar[4])==(fid,rownum,row.get('raw_url',row.get('url','')),row.get('label',''))
                source=row.get('source_dataset',row.get('source',''))
                metadata={k:v for k,v in row.items() if k not in ('url','raw_url')}
                keys=url_keys(ar[3],psl)
                batch.append((ar[0],fid,rownum,ar[3],ar[4],source,family(source),
                    row.get('source_label',''),row.get('source_record_id',''),
                    row.get('source_date',row.get('date','')),0,
                    json.dumps(metadata,ensure_ascii=False,separators=(',',':')),ar[5],*keys))
                if len(batch)>=5000:
                    db.executemany('INSERT INTO samples VALUES ('+','.join('?'*20)+')',batch)
                    state(db,f'file_{fid}_last_row',rownum); db.commit(); batch.clear()
                    atomic_json(OUT/'progress.json',{'stage':'metadata_and_keys','file':f['name'],'last_csv_row':rownum})
                if (rownum-1)%200000==0:
                    print(f'  {rownum-1:,} rows committed or in current batch',flush=True)
            if batch:
                db.executemany('INSERT INTO samples VALUES ('+','.join('?'*20)+')',batch)
            state(db,f'file_{fid}_last_row',f['rows']+1); db.commit()
        assert next(audited,None) is None
        offset+=f['rows']
    audit.close()
    state(db,'import_complete',True);db.commit()


def import_upstream(db):
    if state(db,'upstream_complete'): return
    p=EVIDENCE/'phiusiil_uci_967.zip'
    if not p.exists():
        raise RuntimeError('Official complete UCI snapshot missing; leave candidates quarantined.')
    with zipfile.ZipFile(p) as z:
        member=next(n for n in z.namelist() if n.lower().endswith('.csv'))
        last=state(db,'upstream_last_row') or 0
        with z.open(member) as f:
            reader=csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline=''))
            assert 'URL' in reader.fieldnames and 'label' in reader.fieldnames
            batch=[]; total=0
            for number,row in enumerate(reader,1):
                total=number
                if number<=last:continue
                assert row['label'] in ('0','1')
                batch.append((number,row['URL'],row['label'],str(1-int(row['label']))))
                if len(batch)>=5000:
                    db.executemany('INSERT INTO upstream VALUES (?,?,?,?)',batch)
                    state(db,'upstream_last_row',number);db.commit();batch.clear()
            db.executemany('INSERT INTO upstream VALUES (?,?,?,?)',batch)
    assert total==235795, ('Unexpected UCI row count; review snapshot',total)
    state(db,'upstream_last_row',total)
    state(db,'upstream_sha256',hashfile(p));state(db,'upstream_complete',True);db.commit()


def derive(db):
    if state(db,'derive_complete'):return
    print('Indexing keys and official label evidence',flush=True)
    db.executescript('''CREATE INDEX IF NOT EXISTS ix_sample_raw ON samples(raw_url);
      CREATE INDEX IF NOT EXISTS ix_sample_sem ON samples(semantic_key);
      CREATE INDEX IF NOT EXISTS ix_sample_domain ON samples(domain_group);
      CREATE INDEX IF NOT EXISTS ix_upstream_raw ON upstream(raw_url,project_label);
      CREATE TABLE IF NOT EXISTS semantic_groups AS SELECT semantic_key,COUNT(*) n,
        COUNT(DISTINCT raw_url) raw_variants,MAX(original_label='0') has0,
        MAX(original_label='1') has1,MIN(sample_id) representative_id
        FROM samples GROUP BY semantic_key;
      CREATE UNIQUE INDEX IF NOT EXISTS ix_sem_group ON semantic_groups(semantic_key);
      CREATE TABLE IF NOT EXISTS raw_groups AS SELECT raw_url,COUNT(*) n,
        MIN(sample_id) representative_id FROM samples GROUP BY raw_url;
      CREATE UNIQUE INDEX IF NOT EXISTS ix_raw_group ON raw_groups(raw_url);
      CREATE TABLE IF NOT EXISTS upstream_groups AS SELECT raw_url,COUNT(*) n,
        COUNT(DISTINCT project_label) label_count,MIN(project_label) project_label,
        MIN(original_label) upstream_label,MIN(row_id) upstream_row_id
        FROM upstream GROUP BY raw_url;
      CREATE UNIQUE INDEX IF NOT EXISTS ix_up_group ON upstream_groups(raw_url);
    ''')
    last=state(db,'decision_last_id') or 0
    query='''SELECT s.sample_id,s.file_id,s.original_label,s.source_family,
        s.audit_syntax_issues,s.scheme_status,s.domain_status,
        g.has0,g.has1,u.label_count,u.project_label,u.upstream_label,s.domain_group
        FROM samples s JOIN semantic_groups g USING(semantic_key)
        LEFT JOIN upstream_groups u USING(raw_url) WHERE s.sample_id>? ORDER BY s.sample_id'''
    cur=db.execute(query,(last,));batch=[]
    for row in cur:
        sid,fid,label,source,issues,scheme,domain,has0,has1,ucount,ulabel,uoriginal,group=row
        evidence=('UPSTREAM_CONFLICT' if ucount and ucount>1 else
                  'EXACT_LABEL_MATCH' if ucount==1 and ulabel==label else
                  'UPSTREAM_LABEL_MISMATCH' if ucount else 'NO_EXACT_UPSTREAM_MATCH')
        reason=''
        if fid==2: reason='EXTRACTED_CANDIDATE_UNVERIFIED'
        elif has0 and has1: reason='SEMANTIC_LABEL_CONFLICT'
        elif ucount and ucount>1: reason='UPSTREAM_LABEL_CONFLICT'
        elif ucount==1 and ulabel!=label: reason='UPSTREAM_LABEL_MISMATCH'
        elif scheme!='EXPLICIT_HTTP_S': reason='MISSING_EXPLICIT_SCHEME'
        elif issues: reason='AUDIT_SYNTAX_REVIEW'
        elif domain!='RESOLVED': reason='UNRESOLVED_DOMAIN'
        elif source!='PhiUSIIL_UCI_967': reason='SOURCE_PROVENANCE_NOT_RECONCILED'
        elif evidence!='EXACT_LABEL_MATCH': reason='OFFICIAL_ROW_EVIDENCE_MISSING'
        status='QUARANTINED' if reason else 'ELIGIBLE'
        batch.append((sid,status,reason or 'OFFICIAL_RESEARCH_LABEL_CORROBORATED',evidence,uoriginal,None))
        if len(batch)>=5000:
            db.executemany('INSERT INTO decisions VALUES (?,?,?,?,?,?)',batch)
            state(db,'decision_last_id',sid);db.commit();batch.clear()
    if batch:
        db.executemany('INSERT INTO decisions VALUES (?,?,?,?,?,?)',batch)
        state(db,'decision_last_id',batch[-1][0]);db.commit()
    # Dedupe only eligible records; an unverified row never inherits approval.
    db.executescript('''CREATE TABLE IF NOT EXISTS eligible_representatives AS
      SELECT semantic_key,MIN(s.sample_id) sample_id FROM samples s JOIN decisions d USING(sample_id)
      WHERE d.status='ELIGIBLE' GROUP BY semantic_key;
      CREATE UNIQUE INDEX IF NOT EXISTS ix_eligible_rep ON eligible_representatives(sample_id);
      UPDATE decisions SET status='EXCLUDED',primary_reason='VERIFIED_SEMANTIC_DUPLICATE'
      WHERE status='ELIGIBLE' AND sample_id NOT IN(SELECT sample_id FROM eligible_representatives);
    ''')
    db.create_function('split_for',1,split_for,deterministic=True)
    db.execute("UPDATE decisions SET split=split_for((SELECT domain_group FROM samples s WHERE s.sample_id=decisions.sample_id)) WHERE status='ELIGIBLE'")
    counts=db.execute("SELECT split,original_label,COUNT(*) FROM decisions JOIN samples USING(sample_id) WHERE status='ELIGIBLE' GROUP BY split,original_label").fetchall()
    observed={(s,l):n for s,l,n in counts}
    viable=all(observed.get((s,l),0)>=100 for s in SPLITS for l in ('0','1'))
    state(db,'split_gate',{'passed':viable,'minimum_per_class_per_split':100,'counts':counts})
    if viable:
        db.execute("UPDATE decisions SET status='ACCEPTED' WHERE status='ELIGIBLE'")
    else:
        db.execute("UPDATE decisions SET status='QUARANTINED',primary_reason='INSUFFICIENT_TWO_CLASS_SPLIT',split=NULL WHERE status='ELIGIBLE'")
    state(db,'derive_complete',True);db.commit()


def export_query(db,name,query):
    done='export_'+name
    if state(db,done) and (OUT/name).exists():return
    p=OUT/name;tmp=p.with_suffix(p.suffix+'.partial');cur=db.execute(query)
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow([x[0] for x in cur.description]);w.writerows(cur)
    tmp.replace(p);state(db,done,True);db.commit()


def summarize(db,r):
    def rows(q): return [list(x) for x in db.execute(q)]
    def one(q): return db.execute(q).fetchone()[0]
    checks={}
    for column in ('raw_url','semantic_key','domain_group','registered_domain','icann_domain'):
        checks[column]=one(f"SELECT COUNT(*) FROM (SELECT {column} FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND {column}<>'' GROUP BY {column} HAVING COUNT(DISTINCT split)>1)")
    assert not any(checks.values()),checks
    assert one("SELECT COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE file_id=2 AND status<>'QUARANTINED'")==0
    assert one("SELECT COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND (evidence_status<>'EXACT_LABEL_MATCH' OR source_family<>'PhiUSIIL_UCI_967' OR scheme_status<>'EXPLICIT_HTTP_S' OR audit_syntax_issues<>'' OR domain_status<>'RESOLVED')")==0
    assert one('SELECT COUNT(*) FROM samples')==r['global']['rows']==one('SELECT COUNT(*) FROM decisions')
    psl=(EVIDENCE/'public_suffix_list.dat').read_text(encoding='utf-8')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'stage':'DATA_PREPARATION_ONLY',
      'status':'READY_FOR_REVIEW' if state(db,'split_gate')['passed'] else 'BLOCKED_INSUFFICIENT_APPROVED_DATA',
      'input_records':r['global']['rows'],'audit_not_rerun':True,
      'dispositions':rows('SELECT status,COUNT(*) FROM decisions GROUP BY status'),
      'primary_reasons':rows('SELECT status,primary_reason,COUNT(*) FROM decisions GROUP BY status,primary_reason'),
      'file_dispositions':rows('SELECT file_id,status,COUNT(*) FROM samples JOIN decisions USING(sample_id) GROUP BY file_id,status'),
      'raw_duplicate_groups':one('SELECT COUNT(*) FROM raw_groups WHERE n>1'),
      'raw_duplicate_excess':one('SELECT SUM(n-1) FROM raw_groups'),
      'semantic_duplicate_groups':one('SELECT COUNT(*) FROM semantic_groups WHERE n>1'),
      'semantic_duplicate_excess':one('SELECT SUM(n-1) FROM semantic_groups'),
      'semantic_multiple_raw_groups':one('SELECT COUNT(*) FROM semantic_groups WHERE raw_variants>1'),
      'semantic_conflict_groups':one('SELECT COUNT(*) FROM semantic_groups WHERE has0 AND has1'),
      'semantic_conflict_rows':one('SELECT COALESCE(SUM(n),0) FROM semantic_groups WHERE has0 AND has1'),
      'upstream_rows':one('SELECT COUNT(*) FROM upstream'),
      'upstream_conflict_urls':one('SELECT COUNT(*) FROM upstream_groups WHERE label_count>1'),
      'evidence_by_source':rows('SELECT source_name,original_label,evidence_status,COUNT(*) FROM samples JOIN decisions USING(sample_id) GROUP BY source_name,original_label,evidence_status'),
      'domain_status_counts':rows('SELECT scheme_status,domain_status,COUNT(*) FROM samples GROUP BY scheme_status,domain_status'),
      'scheme_status_counts':rows('SELECT scheme_status,COUNT(*) FROM samples GROUP BY scheme_status'),
      'split_counts':rows("SELECT split,original_label,COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY split,original_label"),
      'split_domains':rows("SELECT split,COUNT(DISTINCT domain_group) FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY split"),
      'accepted_source_counts':rows("SELECT source_family,original_label,COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY source_family,original_label"),
      'accepted_scheme_counts':rows("SELECT substr(lower(raw_url),1,instr(raw_url,':')-1),original_label,COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY 1,2"),
      'trusted_date_rows':one('SELECT COUNT(*) FROM samples WHERE date_verified=1'),
      'accepted_raw_date_nonempty':one("SELECT COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND source_date_raw<>''"),
      'cross_split_overlap':checks,'split_gate':state(db,'split_gate'),
      'psl_version':[line for line in psl.splitlines() if line.startswith('// VERSION:') or line.startswith('// COMMIT:')],
      'upstream_sha256':state(db,'upstream_sha256')}
    training=dict(db.execute("SELECT original_label,COUNT(*) FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND split='Training' GROUP BY original_label"))
    total=sum(training.values())
    result['training_only_class_weights']={k:total/(2*v) for k,v in training.items()} if len(training)==2 else None
    atomic_json(OUT/'preparation_results.json',result)
    export_query(db,'decision_manifest.csv','''SELECT sample_id,file_id,source_csv_row,status,primary_reason,evidence_status,split
        FROM samples JOIN decisions USING(sample_id) ORDER BY sample_id''')
    export_query(db,'exact_duplicate_manifest.csv','''SELECT sample_id,file_id,source_csv_row,g.representative_id
        FROM samples s JOIN raw_groups g USING(raw_url) WHERE g.n>1 ORDER BY sample_id''')
    export_query(db,'semantic_duplicate_manifest.csv','''SELECT sample_id,file_id,source_csv_row,semantic_key,g.n,g.raw_variants,g.has0 AND g.has1 AS conflict
        FROM samples s JOIN semantic_groups g USING(semantic_key) WHERE g.n>1 ORDER BY sample_id''')
    export_query(db,'accepted_provenance.csv','''SELECT s.sample_id,s.file_id,s.source_csv_row,s.source_name,s.original_label,s.original_source_label,
        u.upstream_row_id,u.upstream_label,s.registered_domain,s.icann_domain,s.domain_group,d.split
        FROM samples s JOIN decisions d USING(sample_id) JOIN upstream_groups u USING(raw_url) WHERE d.status='ACCEPTED' ORDER BY s.sample_id''')
    if state(db,'split_gate')['passed']:
        for split in SPLITS:
            filename=split.lower().replace(' ','_')+'.csv'
            export_query(db,filename,f"SELECT sample_id,raw_url,CAST(original_label AS INTEGER) label FROM samples JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND split='{split}' ORDER BY sample_id")
    atomic_json(OUT/'progress.json',{'stage':'complete','status':result['status'],'next_stage_authorized':False})
    state(db,'complete',True);db.commit()
    print(json.dumps({k:result[k] for k in ('status','dispositions','split_counts','cross_split_overlap')},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--import-only',action='store_true');args=parser.parse_args()
    db,r=setup()
    if state(db,'complete'):
        print('Completed run preserved; no work repeated.');db.close();return
    ingest(db,r)
    if not args.import_only:
        import_upstream(db);derive(db);summarize(db,r)
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close()


if __name__=='__main__':main()
