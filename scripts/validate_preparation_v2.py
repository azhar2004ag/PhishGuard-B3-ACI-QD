"""Independent export, leakage, preservation and real-data checkpoint verification."""
import csv
import hashlib
import json
import sqlite3
from datetime import datetime,timezone
from pathlib import Path
import prepare_model_b_v2 as prep
from prepare_model_b import hashfile,atomic_json

ROOT,OUT,OLD=prep.ROOT,prep.OUT,prep.OLD


def selection_digest(rows):
    return hashlib.sha256(json.dumps(list(rows),separators=(',',':')).encode()).hexdigest()


def replay_selection(live):
    """Interrupt after 5,000 real selected records, then resume and compare ranks."""
    folder=OUT/'validation_evidence';folder.mkdir(exist_ok=True)
    db=sqlite3.connect(folder/'selection_resume.sqlite3',uri=True)
    db.executescript('''PRAGMA cache_size=-32768; PRAGMA temp_store=FILE;
      CREATE TABLE IF NOT EXISTS checkpoints(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE IF NOT EXISTS selected(sample_id INTEGER PRIMARY KEY,selection_rank INTEGER,selection_reason TEXT);
      CREATE TABLE IF NOT EXISTS decisions(sample_id INTEGER PRIMARY KEY,status TEXT,reason TEXT,split TEXT);
    ''')
    db.execute('ATTACH DATABASE ? AS actual',(f'file:{(OUT/"preparation_v2.sqlite3").as_posix()}?mode=ro',))
    if not prep.mark(db,'pool_complete'):
        db.executescript('''CREATE TABLE IF NOT EXISTS selection_pool AS SELECT * FROM actual.selection_pool;
          CREATE INDEX IF NOT EXISTS ix_strata ON selection_pool(source_name,length_bucket,rarity DESC,sample_hash);
          CREATE INDEX IF NOT EXISTS ix_id ON selection_pool(sample_id);
          INSERT OR IGNORE INTO decisions SELECT sample_id,'ELIGIBLE','REPLAY_ONLY',NULL FROM selection_pool;''')
        prep.mark(db,'pool_complete',True)
        prep.mark(db,'pool_feature_availability',prep.mark(live,'pool_feature_availability'));db.commit()
    expected=list(live.execute('SELECT sample_id,selection_rank,selection_reason FROM selected ORDER BY selection_rank'))
    old_out=prep.OUT;prep.OUT=folder
    try:
        if not prep.mark(db,'intentional_interrupt_observed'):
            db.executescript('''CREATE TRIGGER IF NOT EXISTS pause_at_5000 BEFORE INSERT ON selected
              WHEN NEW.selection_rank>5000 BEGIN SELECT RAISE(ABORT,'INTENTIONAL_CHECKPOINT_TEST'); END;''')
            try:
                prep.select_schemeless(db)
                raise AssertionError('Expected checkpoint test interruption')
            except sqlite3.IntegrityError as exc:
                assert 'INTENTIONAL_CHECKPOINT_TEST' in str(exc)
                db.rollback()
            assert db.execute('SELECT COUNT(*) FROM selected').fetchone()[0]==5000
            assert prep.mark(db,'rare_seed_complete') is True
            assert prep.mark(db,'balanced_next') is not None
            prep.mark(db,'intentional_interrupt_observed',True);db.commit()
        db.execute('DROP TRIGGER IF EXISTS pause_at_5000');db.commit()
        if not prep.mark(db,'selection_complete'):prep.select_schemeless(db)
        actual=list(db.execute('SELECT sample_id,selection_rank,selection_reason FROM selected ORDER BY selection_rank'))
        assert actual==expected,'Resumed selection differs from initial selection'
    finally:
        prep.OUT=old_out
        db.close()
    return {'interrupted_after_selected_rows':5000,'resumed_rows':len(expected),
            'identical_ids_order_and_reasons':True,'sha256':selection_digest(expected)}


def main():
    c=sqlite3.connect(f'file:{(OUT/"preparation_v2.sqlite3").as_posix()}?mode=ro',uri=True)
    c.execute('PRAGMA cache_size=-65536')
    r=json.loads((OUT/'preparation_results_v2.json').read_text(encoding='utf-8'))
    assert prep.mark(c,'preparation_complete')
    assert c.execute('PRAGMA quick_check').fetchall()==[('ok',)]
    c.execute('ATTACH DATABASE ? AS v1',(f'file:{(OLD/"preparation.sqlite3").as_posix()}?mode=ro',))
    one=lambda q:c.execute(q).fetchone()[0]
    assert one('SELECT COUNT(*) FROM records')==1490620==one('SELECT COUNT(*) FROM decisions')
    assert one('''SELECT COUNT(*) FROM records r LEFT JOIN v1.samples s USING(sample_id) WHERE s.sample_id IS NULL
       OR r.raw_url<>s.raw_url OR r.original_label<>s.original_label OR r.source_name<>s.source_name
       OR r.original_source_label<>s.original_source_label OR r.source_csv_row<>s.source_csv_row''')==0
    assert one("SELECT COUNT(*) FROM records WHERE label<>CASE WHEN file_id=2 THEN 0 ELSE CAST(original_label AS INTEGER) END")==0
    assert one("SELECT COUNT(*) FROM records WHERE file_id=2 AND label_kind='USER_ASSIGNED_LEGITIMATE' AND original_label='' AND label=0")==18138
    assert one("SELECT COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND (syntax_issues<>'' OR domain_status<>'RESOLVED')")==0
    assert one("SELECT COUNT(*) FROM records r JOIN decisions d USING(sample_id) JOIN semantic_groups g USING(semantic_key) WHERE g.lo<>g.hi AND d.status<>'QUARANTINED'")==0
    assert one("SELECT COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND research_evidence=0 AND split<>'Training'")==0
    assert one("SELECT COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND label_kind='USER_ASSIGNED_LEGITIMATE' AND split<>'Training'")==0
    assert one("SELECT COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND split<>'Training' AND (prior_status<>'ACCEPTED' OR split<>prior_split)")==0
    overlap={key:one(f"SELECT COUNT(*) FROM(SELECT {key} FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND {key}<>'' GROUP BY {key} HAVING COUNT(DISTINCT split)>1)") for key in ('raw_url','semantic_key','domain_group','registered_domain','icann_domain')}
    assert not any(overlap.values())
    assert one("SELECT COUNT(*) FROM(SELECT semantic_key FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY semantic_key HAVING COUNT(*)>1)")==0
    assert one('SELECT COUNT(*) FROM selected')==10000
    assert one("SELECT COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE scheme_missing=1 AND status='ACCEPTED' AND sample_id NOT IN(SELECT sample_id FROM selected)")==0
    assert one("SELECT COUNT(*) FROM selected JOIN records USING(sample_id) JOIN decisions USING(sample_id) WHERE scheme_missing<>1 OR status<>'ACCEPTED' OR split<>'Training'")==0
    max_domain=one('SELECT MAX(n) FROM(SELECT COUNT(*) n FROM selected JOIN records USING(sample_id) GROUP BY domain_group)')
    assert max_domain<=prep.DOMAIN_CAP
    manifest=json.loads((OUT/'input_manifest_v2.json').read_text(encoding='utf-8'))
    for name,meta in manifest.items():assert hashfile(ROOT/name)==meta['sha256'],('Protected input changed',name)
    exports={}
    for split in prep.SPLITS:
        name=split.lower().replace(' ','_')+'.csv'
        expected=iter(c.execute("SELECT sample_id,raw_url,label FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND split=? ORDER BY sample_id",(split,)))
        count=0
        with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);assert reader.fieldnames==['sample_id','raw_url','label']
            for row in reader:
                assert (int(row['sample_id']),row['raw_url'],int(row['label']))==next(expected)
                count+=1
        assert next(expected,None) is None
        exports[name]=count
    assert sum(exports.values())==one("SELECT COUNT(*) FROM decisions WHERE status='ACCEPTED'")
    csv_expected={
      'decision_manifest_v2.csv':1490620,
      'quarantine_manifest_v2.csv':one("SELECT COUNT(*) FROM decisions WHERE status='QUARANTINED'"),
      'selected_schemeless_10000.csv':10000,
      'schemeless_reserve.csv':593657-10000,
      'exact_duplicate_manifest_v2.csv':one('SELECT SUM(n) FROM exact_groups WHERE n>1'),
      'semantic_duplicate_manifest_v2.csv':one('SELECT SUM(n) FROM semantic_groups WHERE n>1')}
    for name,n in csv_expected.items():
        with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.reader(f);next(reader);actual=sum(1 for _ in reader)
        assert actual==n,(name,actual,n)
        exports[name]=actual
    with (OUT/'feature_distribution_v2.csv').open(encoding='utf-8-sig',newline='') as f:
        feat=list(csv.DictReader(f))
    for cohort,label in {(x['cohort'],x['label']) for x in feat}:
        group=[x for x in feat if x['cohort']==cohort and x['label']==label]
        n=int(group[0]['denominator_rows'])
        assert sum(int(x['value']) for x in group if x['metric'].startswith('length_bin_'))==n
        assert sum(int(x['value']) for x in group if x['metric'].startswith('entropy_bin_'))==n
        assert all(0<=int(x['value'])<=n for x in group if x['metric'] in prep.FEATURES)
    replay=replay_selection(c)
    result={'validated_utc':datetime.now(timezone.utc).isoformat(),'status':'READY_FOR_REVIEW',
      'sqlite_quick_check':'ok','protected_artifacts_sha256_unchanged':len(manifest),
      'raw_url_original_label_and_source_mismatches':0,'all_conflict_members_quarantined':True,
      'source_or_user_only_records_in_reference_sets':0,'cross_split_overlap':overlap,
      'selected_schemeless':10000,'max_selected_per_domain':max_domain,
      'export_row_counts':exports,'selection_resume_replay':replay,
      'feature_distributions_internal_consistency':'passed',
      'no_external_url_requests':True,'feature_engineering_started':False,'model_training_started':False,
      'aci_updates_started':False}
    atomic_json(OUT/'validation_results_v2.json',result)
    r['status']='READY_FOR_REVIEW';atomic_json(OUT/'preparation_results_v2.json',r)
    atomic_json(OUT/'progress_v2.json',{'stage':'complete','status':'READY_FOR_REVIEW','next_stage_authorized':False})
    print(json.dumps(result,indent=2));c.close()


if __name__=='__main__':main()
