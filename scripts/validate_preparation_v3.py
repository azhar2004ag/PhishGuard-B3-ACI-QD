"""Independent conservation, export and split isolation checks. No audit or URL access."""
import csv
import json
import sqlite3
from datetime import datetime,timezone
from prepare_model_b_v3 import ROOT,OUT,OLD,SPLITS,np,allocate,hashfile,atomic_json,protect,log


def checkpoint_tests():
    # Use only existing aggregate counts. No fabricated URLs or dataset records.
    all_counts=np.load(OUT/'group_counts.npy',mmap_mode='r')
    production_order=np.load(OUT/'group_order.npy')
    subset=all_counts[production_order[:2048]].copy()
    order=np.arange(len(subset));weights=np.load(OUT/'objective_weights.npy')
    a=np.full(len(subset),-1,dtype=np.int8)
    list(allocate(subset,order,weights,a))
    b=np.full(len(subset),-1,dtype=np.int8)
    for pos,_,_ in allocate(subset,order,weights,b):
        if pos==736:break
    list(allocate(subset,order,weights,b,start=737))
    assert np.array_equal(a,b)
    list(allocate(subset,order,weights,a,refine=True))
    for pos,_,_ in allocate(subset,order,weights,b,refine=True):
        if pos==391:break
    list(allocate(subset,order,weights,b,start=392,refine=True))
    assert np.array_equal(a,b)
    again=np.full(len(subset),-1,dtype=np.int8)
    list(allocate(subset,order,weights,again));list(allocate(subset,order,weights,again,refine=True))
    assert np.array_equal(a,again)
    return {'real_domain_groups_used':len(subset),'greedy_resume_equivalence':True,
            'refinement_resume_equivalence':True,'deterministic_replay':True}


def main():
    results=json.loads((OUT/'preparation_results_v3.json').read_text())
    c=sqlite3.connect(f'file:{(OUT/"preparation_v3.sqlite3").as_posix()}?mode=ro',uri=True)
    assert c.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    c.execute('ATTACH DATABASE ? AS old',(f'file:{(OLD/"preparation_v2.sqlite3").as_posix()}?mode=ro',))
    scalar=lambda q:c.execute(q).fetchone()[0]
    assert scalar('SELECT COUNT(*) FROM records')==scalar('SELECT COUNT(*) FROM dataset')==790103
    assert dict(c.execute('SELECT label,COUNT(*) FROM dataset GROUP BY label'))=={0:417522,1:372581}
    cols=[r[1] for r in c.execute('PRAGMA old.table_info(records)')]
    selected=','.join('r.'+name for name in cols)
    v2=f"SELECT {selected} FROM old.records r JOIN old.decisions d USING(sample_id) WHERE d.status='ACCEPTED'"
    v3=f'SELECT {selected} FROM records r'
    assert scalar(f'SELECT COUNT(*) FROM ({v2} EXCEPT {v3})')==0
    assert scalar(f'SELECT COUNT(*) FROM ({v3} EXCEPT {v2})')==0
    assert scalar("SELECT COUNT(*) FROM records r JOIN old.decisions d USING(sample_id) WHERE r.v2_split<>d.split")==0
    duplicates={key:scalar(f'SELECT COUNT(*) FROM (SELECT {key} FROM records GROUP BY {key} HAVING COUNT(*)>1)') for key in ('sample_id','raw_url','semantic_key')}
    assert not any(duplicates.values()),duplicates
    overlap={key:scalar(f"SELECT COUNT(*) FROM (SELECT {key} FROM dataset WHERE {key}<>'' GROUP BY {key} HAVING COUNT(DISTINCT split_index)>1)")
             for key in ('sample_id','raw_url','semantic_key','domain_group','registered_domain','icann_domain')}
    assert not any(overlap.values()),overlap
    assert scalar('SELECT COUNT(*) FROM assignment WHERE split_index NOT BETWEEN 0 AND 4')==0
    assert scalar('SELECT COUNT(*) FROM records WHERE scheme_missing=1')==10000
    log('population_and_domain_isolation_validated')
    export_counts={}
    for i,name in enumerate(SPLITS):
        path=OUT/(name.lower().replace(' ','_')+'.csv');count=0
        assert hashfile(path)==results['exports'][path.name]['sha256']
        cursor=c.execute('SELECT sample_id,raw_url,label FROM dataset WHERE split_index=? ORDER BY sample_id',(i,))
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);assert reader.fieldnames==['sample_id','raw_url','label']
            for row in reader:
                assert (int(row['sample_id']),row['raw_url'],int(row['label']))==cursor.fetchone()
                count+=1
        assert cursor.fetchone() is None and count>0
        assert c.execute('SELECT COUNT(DISTINCT label) FROM dataset WHERE split_index=?',(i,)).fetchone()[0]==2
        export_counts[name]=count
    with (OUT/'sample_metadata_v3.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f);fields=next(reader)
        allowed={r[1] for r in c.execute('PRAGMA table_info(records)')}|{'split_index'}
        assert set(fields)<=allowed
        cursor=c.execute('SELECT '+','.join(fields)+' FROM dataset ORDER BY sample_id');n=0
        for row in reader:
            assert row==['' if v is None else str(v) for v in cursor.fetchone()];n+=1
        assert n==790103 and cursor.fetchone() is None
    groups=json.loads((OUT/'group_names.json').read_text());counts=np.load(OUT/'group_counts.npy',mmap_mode='r')
    assignment=dict(c.execute('SELECT domain_group,split_index FROM assignment'))
    assert len(groups)==len(assignment)
    schema=json.loads((OUT/'stratification_schema.json').read_text())
    assert counts.sum(axis=0).tolist()==schema['totals']
    for i,name in enumerate(SPLITS):
        assert int(counts[np.array([assignment[g]==i for g in groups]),0].sum())==export_counts[name]
    replay=checkpoint_tests()
    c.close()
    protected=protect()
    validation={'status':'READY_FOR_REVIEW','validated_utc':datetime.now(timezone.utc).isoformat(),
      'sqlite_quick_check':'ok','accepted_population_rows':790103,'class_counts':{'0':417522,'1':372581},
      'all_v2_record_columns_preserved':cols,'population_difference_both_directions':0,
      'duplicate_groups':duplicates,'cross_split_overlap':overlap,'export_row_counts':export_counts,
      'metadata_rows_verified':790103,'protected_file_hashes_unchanged':len(protected['files']),
      'calibration_sets_independent':True,'all_splits_have_both_classes':True,
      'selected_schemeless_preserved':10000,'checkpoint_tests':replay,
      'feature_engineering_started':False,'model_training_started':False,'network_url_access':False}
    atomic_json(OUT/'validation_results_v3.json',validation)
    results['status']='READY_FOR_REVIEW';atomic_json(OUT/'preparation_results_v3.json',results)
    log('READY_FOR_REVIEW',rows=790103,export_counts=export_counts)


if __name__=='__main__':main()
