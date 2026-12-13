"""Offline V3 resplit of the unchanged V2 accepted population. No URL parsing or model fit."""
import csv
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.stage3_runtime'))
import numpy as np
import psutil
from prepare_model_b import atomic_json, hashfile
from prepare_model_b_v2 import FEATURES, SPLITS

OLD = ROOT / 'artifacts/data_preparation/model_b_v2'
STAGE3 = ROOT / 'artifacts/feature_engineering/model_b'
OUT = ROOT / 'artifacts/data_preparation/model_b_v3'
RATIOS = np.array([.6, .1, .1, .1, .1])
SEED = 'PhishGuard-B3-ACI-QD-ModelB-V3-20261210'


def mark(c, key, value=None):
    if value is None:
        r = c.execute('SELECT value FROM checkpoints WHERE key=?', (key,)).fetchone()
        return json.loads(r[0]) if r else None
    c.execute('INSERT OR REPLACE INTO checkpoints VALUES (?,?)', (key, json.dumps(value)))


def log(stage, **values):
    import shutil
    item = dict(utc=datetime.now(timezone.utc).isoformat(), stage=stage,
        rss_bytes=psutil.Process().memory_info().rss,
        available_ram_bytes=psutil.virtual_memory().available,
        disk_free_bytes=shutil.disk_usage(OUT).free, **values)
    with (OUT / 'resource_usage_v3.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(item) + '\n')
    print(stage + ' ' + json.dumps(values), flush=True)


def protect():
    path = OUT / 'input_manifest_v3.json'
    if path.exists():
        manifest = json.loads(path.read_text(encoding='utf-8'))
        for name, meta in manifest['files'].items():
            assert hashfile(ROOT / name) == meta['sha256'], name
        return manifest
    # Verify the previously accepted evidence, then snapshot V2 and Stage 3 in full.
    prior = json.loads((STAGE3 / 'input_manifest.json').read_text(encoding='utf-8'))
    for name, meta in prior['files'].items():
        assert hashfile(ROOT / name) == meta['sha256'], name
    files = list(ROOT.glob('*.csv'))
    for directory in (OLD, STAGE3):
        files += [p for p in directory.rglob('*') if p.is_file() and
                  not p.name.endswith(('-wal', '-shm')) and '__pycache__' not in p.parts]
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Original CSVs, all stable V2 and Stage 3 files; excludes SQLite transient WAL/SHM and Python bytecode',
        'files': {str(p.relative_to(ROOT)): {'sha256': hashfile(p), 'bytes': p.stat().st_size}
                  for p in sorted(set(files))}}
    atomic_json(path, manifest)
    return manifest


def import_accepted(c):
    if mark(c, 'import_complete'):
        return
    c.execute('ATTACH DATABASE ? AS v2', (f'file:{(OLD / "preparation_v2.sqlite3").as_posix()}?mode=ro',))
    assert c.execute('PRAGMA v2.quick_check').fetchone()[0] == 'ok'
    c.execute('BEGIN')
    c.execute('''CREATE TABLE records AS SELECT r.*, d.split AS v2_split,
      CASE WHEN research_evidence=1 THEN 'RESEARCH_CORROBORATED_EXISTING'
           WHEN label_kind='USER_ASSIGNED_LEGITIMATE' THEN 'USER_ASSIGNED_NO_INDEPENDENT_VERIFICATION'
           ELSE 'SOURCE_ASSIGNED_NO_INDEPENDENT_VERIFICATION' END AS confidence_tier
      FROM v2.records r JOIN v2.decisions d USING(sample_id) WHERE d.status='ACCEPTED' ''')
    for statement in '''CREATE UNIQUE INDEX ix_id ON records(sample_id);
      CREATE INDEX ix_domain ON records(domain_group);
      CREATE INDEX ix_semantic ON records(semantic_key);
      CREATE TABLE assignment(domain_group TEXT PRIMARY KEY, split_index INTEGER NOT NULL);
      CREATE VIEW dataset AS SELECT r.*,a.split_index FROM records r JOIN assignment a USING(domain_group)'''.split(';'):
        c.execute(statement)
    assert dict(c.execute('SELECT label,COUNT(*) FROM records GROUP BY label')) == {0:417522,1:372581}
    assert c.execute("SELECT COUNT(*) FROM records WHERE domain_group IS NULL OR domain_group='' ").fetchone()[0] == 0
    # Existing ICANN groups are coarser than PRIVATE eTLD+1; verify closure instead of reparsing URLs.
    for key in ('registered_domain', 'icann_domain', 'semantic_key'):
        assert c.execute(f"SELECT COUNT(*) FROM (SELECT {key} FROM records WHERE {key}<>'' GROUP BY {key} HAVING COUNT(DISTINCT domain_group)>1)").fetchone()[0] == 0, key
    mark(c, 'import_complete', True)
    c.commit()
    c.execute('DETACH DATABASE v2')
    log('accepted_population_copied', rows=790103)


def build_vectors(c):
    if mark(c, 'vectors_complete'):
        return
    sources = [r[0] for r in c.execute('SELECT DISTINCT source_name FROM records ORDER BY source_name')]
    trusts = [r[0] for r in c.execute('SELECT DISTINCT confidence_tier FROM records ORDER BY confidence_tier')]
    columns = [('rows', 'rows'), ('class:0','class'), ('class:1','class')]
    columns += [('source:'+s, 'source') for s in sources]
    source_labels = list(c.execute('SELECT DISTINCT source_name,label FROM records ORDER BY 1,2'))
    columns += [(f'source_class:{s}:{y}', 'source_class') for s,y in source_labels]
    columns += [('trust:'+s, 'trust') for s in trusts]
    columns += [('attribute:'+f, 'attribute') for f in FEATURES]
    columns += [(f'attribute_class:{f}:{y}', 'attribute_class') for f in FEATURES for y in (0,1)]
    names = [x[0] for x in columns]; index = {x:i for i,x in enumerate(names)}
    domains = [r[0] for r in c.execute('SELECT DISTINCT domain_group FROM records ORDER BY domain_group')]
    di = {d:i for i,d in enumerate(domains)}
    counts = np.zeros((len(domains), len(columns)), dtype=np.int32)
    for group, y, source, trust, flags in c.execute('SELECT domain_group,label,source_name,confidence_tier,flags FROM records ORDER BY sample_id'):
        row = counts[di[group]]
        for key in ('rows',f'class:{y}','source:'+source,f'source_class:{source}:{y}','trust:'+trust):
            row[index[key]] += 1
        for i, f in enumerate(FEATURES):
            if flags & (1<<i):
                row[index['attribute:'+f]] += 1
                row[index[f'attribute_class:{f}:{y}']] += 1
    totals = counts.sum(axis=0)
    family_weight = {'rows':20.,'class':10.,'source':3.,'source_class':3.,'trust':1.,'attribute':3.,'attribute_class':3.}
    active_families = Counter(f for (_,f),total in zip(columns,totals) if total)
    weights = np.array([family_weight[f] / active_families[f] / max(int(total),20)**2 if total else 0.
                       for (_,f),total in zip(columns,totals)])
    # Largest fractions first protects rare/domain-concentrated strata; SHA-256 supplies fixed ties.
    importance = (counts / np.maximum(totals,20)).max(axis=1)
    order = sorted(range(len(domains)), key=lambda i:(-importance[i],-int(counts[i,0]),hashlib.sha256((SEED+domains[i]).encode()).digest()))
    for name,value in [('group_counts',counts),('group_order',np.array(order,dtype=np.int32)),('objective_weights',weights)]:
        np.save(OUT/(name+'.npy'), value)
    atomic_json(OUT/'group_names.json', domains)
    atomic_json(OUT/'stratification_schema.json', {'columns':names,'families':[x[1] for x in columns],
        'totals':totals.tolist(),'family_weights':family_weight,'rare_denominator_floor':20,
        'objective':'sum_j weight_j * sum_s (count_sj - ratio_s * total_j)^2',
        'algorithm':'deterministic indivisible-domain greedy allocation, then two coordinate-descent passes',
        'optimality':'heuristic; no global optimum claimed; no model performance used',
        'groups':len(domains),'available_groups_per_stratum':(counts>0).sum(axis=0).tolist()})
    mark(c,'vectors_complete',True);c.commit()
    log('stratification_vectors_saved',groups=len(domains),dimensions=len(columns))


def allocate(counts, order, weights, assignments, start=0, refine=False):
    """Yield checkpointable assignments; numeric group counts only, no learned features."""
    target = RATIOS[:,None] * counts.sum(axis=0)
    allocated = np.zeros_like(target)
    for split in range(5):
        allocated[split] = counts[assignments==split].sum(axis=0)
    for position in range(start,len(order)):
        group = int(order[position]); vector = counts[group].astype(np.float64)
        old = int(assignments[group])
        if old >= 0:
            allocated[old] -= vector
        delta = ((2*(allocated-target)+vector) * (vector*weights)).sum(axis=1)
        best = int(np.argmin(delta))
        if refine and old>=0 and delta[old] <= delta[best]+1e-14:
            best=old
        allocated[best] += vector; assignments[group]=best
        yield position, group, best


def split_groups(c):
    if mark(c,'split_complete'):
        return
    names=json.loads((OUT/'group_names.json').read_text())
    idx={name:i for i,name in enumerate(names)}
    counts=np.load(OUT/'group_counts.npy',mmap_mode='r')
    order=np.load(OUT/'group_order.npy');weights=np.load(OUT/'objective_weights.npy')
    assigned=np.full(len(names),-1,dtype=np.int8)
    for name,split in c.execute('SELECT domain_group,split_index FROM assignment'):
        assigned[idx[name]]=split
    for pass_id in range(3):
        if mark(c,f'pass_{pass_id}_complete'):continue
        start=mark(c,f'pass_{pass_id}_position') or 0
        batch=[]
        for position,group,split in allocate(counts,order,weights,assigned,start,refine=pass_id>0):
            batch.append((names[group],split))
            if len(batch)==5000 or position==len(order)-1:
                c.executemany('INSERT OR REPLACE INTO assignment VALUES (?,?)',batch)
                mark(c,f'pass_{pass_id}_position',position+1);c.commit();batch=[]
                if (position+1)%100000==0:log('allocation_checkpoint',pass_id=pass_id,groups=position+1)
        mark(c,f'pass_{pass_id}_complete',True);c.commit()
        log('allocation_pass_complete',pass_id=pass_id,rows=[int(counts[assigned==s,0].sum()) for s in range(5)])
    mark(c,'split_complete',True);c.commit()


def export(c, filename, query, args=()):
    path=OUT/filename; old=mark(c,'export_'+filename)
    if old:
        assert hashfile(path)==old['sha256'];return old
    cur=c.execute(query,args);temporary=path.with_suffix('.partial')
    with temporary.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow([x[0] for x in cur.description]);w.writerows(cur)
    temporary.replace(path)
    value={'bytes':path.stat().st_size,'sha256':hashfile(path)}
    mark(c,'export_'+filename,value);c.commit();return value


def summarize(c):
    exports={}
    for i,name in enumerate(SPLITS):
        filename=name.lower().replace(' ','_')+'.csv'
        exports[filename]=export(c,filename,'SELECT sample_id,raw_url,label FROM dataset WHERE split_index=? ORDER BY sample_id',(i,))
    exports['sample_metadata_v3.csv']=export(c,'sample_metadata_v3.csv',
      '''SELECT sample_id,file_id,source_csv_row,original_label,label,label_kind,source_name,source_family,
      original_source_label,source_record_id,source_date_raw,research_evidence,confidence_tier,
      domain_group,registered_domain,icann_domain,semantic_key,flags,v2_split,split_index
      FROM dataset ORDER BY sample_id''')
    def rows(q):return [list(x) for x in c.execute(q)]
    stats={'status':'PREPARED_PENDING_VALIDATION','total_rows':790103,'classes':rows('SELECT label,COUNT(*) FROM records GROUP BY label'),
       'split_names':SPLITS,'target_ratios':RATIOS.tolist(),
       'v2_classes':rows('SELECT v2_split,label,COUNT(*) FROM records GROUP BY v2_split,label'),
       'v3_classes':rows('SELECT split_index,label,COUNT(*) FROM dataset GROUP BY split_index,label'),
       'sources':rows('SELECT split_index,source_name,label,COUNT(*) FROM dataset GROUP BY split_index,source_name,label'),
       'v2_sources':rows('SELECT v2_split,source_name,label,COUNT(*) FROM records GROUP BY v2_split,source_name,label'),
       'trust':rows('SELECT split_index,confidence_tier,label,COUNT(*) FROM dataset GROUP BY split_index,confidence_tier,label'),
       'v2_trust':rows('SELECT v2_split,confidence_tier,label,COUNT(*) FROM records GROUP BY v2_split,confidence_tier,label'),
       'transitions':rows('SELECT v2_split,split_index,COUNT(*) FROM dataset GROUP BY v2_split,split_index'),
       'domain_concentration':rows('SELECT split_index,COUNT(*),MAX(n) FROM (SELECT split_index,domain_group,COUNT(*) n FROM dataset GROUP BY split_index,domain_group) GROUP BY split_index'),
       'top_domains':rows('SELECT domain_group,split_index,COUNT(*) n FROM dataset GROUP BY domain_group ORDER BY n DESC LIMIT 20'),
       'features':{},'v2_features':{},'split_ratios':[], 'exports':exports}
    for i,name in enumerate(FEATURES):
        stats['features'][name]=rows(f'SELECT split_index,label,SUM((flags & {1<<i})<>0) FROM dataset GROUP BY split_index,label')
        stats['v2_features'][name]=rows(f'SELECT v2_split,label,SUM((flags & {1<<i})<>0) FROM records GROUP BY v2_split,label')
    for i,name in enumerate(SPLITS):
        n=sum(r[2] for r in stats['v3_classes'] if r[0]==i)
        stats['split_ratios'].append({'split':name,'rows':n,'target_rows':790103*float(RATIOS[i]),
          'actual_ratio':n/790103,'deviation_rows':n-790103*float(RATIOS[i]),'deviation_percentage_points':100*(n/790103-float(RATIOS[i]))})
    weights={str(y):sum(r[2] for r in stats['v3_classes'] if r[0]==0)/(2*n) for s,y,n in stats['v3_classes'] if s==0}
    stats['optional_training_class_weights']=weights
    atomic_json(OUT/'preparation_results_v3.json',stats)
    for metric in ('sources','v2_sources','trust','v2_trust','transitions'):
        atomic_json(OUT/(metric+'_distribution.json'),stats[metric])
    contract={'architecture':'B3-ACI-QD','model':'B','version':'Data Preparation V3',
       'allowed_feature_inputs':['raw_url'],'target':'label','join_key_not_feature':'sample_id',
       'metadata_not_features':['source_name','source_family','confidence_tier','label_kind','research_evidence','flags','domain_group','split_index','v2_split','source_date_raw'],
       'all_existing_label_tiers_allowed_in_all_splits':True,'labels_not_security_verified':True,
       'raw_urls_labels_and_population_unchanged':True,'stage3_v2_artifacts':'preserved historical artifacts; incompatible with V3 split and forbidden for V3 training',
       'future_feature_fit':'V3 Training only; rebuild vocabulary and scaling after explicit approval; never reuse V2-fitted features',
       'feature_engineering_authorized':False,'training_authorized':False,'calibration_authorized':False,
       'aci_updates_authorized':False,'verified_labels_required_for_future_adaptive_updates':True,
       'optional_class_weights_training_only':weights,'temporal_split':False,
       'temporal_reason':'Existing raw dates lack a verified comparable timestamp policy; no new timestamp verification performed.'}
    atomic_json(OUT/'training_data_contract_v3.json',contract)
    log('exports_and_distributions_saved')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    config={'seed':SEED,'ratios':RATIOS.tolist(),'architecture':'B3-ACI-QD','population':'V2 accepted only',
      'code_sha256':hashfile(Path(__file__)),'previous_sqlite_sha256':hashfile(OLD/'preparation_v2.sqlite3'),
      'psl_sha256':hashfile(ROOT/'artifacts/data_preparation/model_b/evidence/public_suffix_list.dat'),
      'domain_policy':'Reuse frozen V2 ICANN eTLD+1 groups and literal IP groups; PRIVATE groups also remain disjoint',
      'label_policy':'All existing source-assigned/user-assigned labels allowed in every split; no official-source rematching',
      'numpy_version':np.__version__,'refinement_passes':2}
    path=OUT/'run_config_v3.json'
    if path.exists():assert json.loads(path.read_text())==config,'Run configuration changed; preserve existing run.'
    else:atomic_json(path,config)
    protect();log('protected_inputs_verified')
    c=sqlite3.connect(OUT/'preparation_v3.sqlite3',uri=True)
    c.executescript('PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA temp_store=FILE; PRAGMA cache_size=-65536; CREATE TABLE IF NOT EXISTS checkpoints(key TEXT PRIMARY KEY,value TEXT);')
    if mark(c,'preparation_complete'):
        print('V3 preparation already complete; no reallocation or overwrite.');c.close();return
    import_accepted(c);build_vectors(c);split_groups(c);summarize(c)
    mark(c,'preparation_complete',True);c.commit();c.execute('PRAGMA wal_checkpoint(TRUNCATE)');c.close()


if __name__=='__main__':main()
