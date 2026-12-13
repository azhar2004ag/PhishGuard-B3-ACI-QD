"""Offline, resumable preparation V2. Diagnostics are not training features."""
import csv
import hashlib
import ipaddress
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from prepare_model_b import hashfile, atomic_json

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'artifacts/data_preparation/model_b'
OUT=ROOT/'artifacts/data_preparation/model_b_v2'
AUDIT=ROOT/'artifacts/audit_stage1'
SEED='PhishGuard-B3-ACI-QD-ModelB-V2-schemeless-20261209'
FEATURES=['http','https','missing_scheme','ipv4','ipv6','port','userinfo','at_symbol',
          'fragment','punycode','unicode','query_parameters','percent_encoding',
          'subdomains','long_url','special_characters','high_entropy']
PRIORITY=FEATURES[3:]
SPLITS=['Training','Validation','Sigmoid Calibration','Mondrian Conformal Calibration','Testing']
LIMIT=10000
DOMAIN_CAP=10


def mark(c,k,v=None):
    if v is None:
        row=c.execute('SELECT value FROM checkpoints WHERE key=?',(k,)).fetchone()
        return json.loads(row[0]) if row else None
    c.execute('INSERT OR REPLACE INTO checkpoints VALUES (?,?)',(k,json.dumps(v)))


def length_bucket(n):
    return next((i for i,limit in enumerate((100,150,200,300,500,1000)) if n<limit),6)


def diagnostics(raw,host,registered,schemeless,old_issues):
    flags=set();issues=set(filter(None,old_issues.split('|')))
    if schemeless:
        issues-= {'missing_authority_or_host','non_http_s_or_missing_scheme'}
        flags.add('missing_scheme')
    else: flags.add('https' if raw[:8].lower()=='https://' else 'http')
    if '@' in raw:flags.add('at_symbol')
    if '#' in raw:flags.add('fragment')
    if any(ord(x)>127 for x in raw):flags.add('unicode')
    if re.search(r'%[0-9A-Fa-f]{2}',raw):flags.add('percent_encoding')
    if re.search(r'%(?![0-9A-Fa-f]{2})',raw):issues.add('malformed_percent_escape')
    if re.search(r'[<>"{}|^`]',raw):issues.add('unescaped_forbidden_ascii')
    if any(x.isspace() or ord(x)<32 or ord(x)==127 for x in raw):issues.add('whitespace_or_control')
    if '\\' in raw:issues.add('backslash')
    special=sum(not x.isalnum() and x not in '._~-' for x in raw)
    if special:flags.add('special_characters')
    n=len(raw); entropy=-sum((v/n)*math.log2(v/n) for v in Counter(raw).values()) if n else 0.0
    if n>=200:flags.add('long_url')
    if entropy>=4.5:flags.add('high_entropy')
    subdomains=0
    try:
        p=urlsplit(raw if not schemeless or raw.startswith('//') else '//'+raw)
        if not p.hostname:issues.add('missing_host')
        if '@' in p.netloc:flags.add('userinfo')
        auth=p.netloc.rsplit('@',1)[-1]
        port_present=(']:' in auth) if auth.startswith('[') else ':' in auth
        if port_present:
            flags.add('port')
            if p.port is None:issues.add('empty_port')
        if p.query and any(p.query.split('&')):flags.add('query_parameters')
        if any(x.lower().startswith('xn--') for x in (p.hostname or '').split('.')):flags.add('punycode')
        try:
            ip=ipaddress.ip_address(p.hostname or '')
            flags.add('ipv4' if ip.version==4 else 'ipv6')
        except ValueError:
            if registered and host:
                subdomains=max(0,len(host.rstrip('.').split('.'))-len(registered.split('.')))
                if subdomains:flags.add('subdomains')
    except ValueError:issues.add('authority_or_port_parse_error')
    mask=sum(1<<FEATURES.index(f) for f in flags)
    return mask,n,length_bucket(n),entropy,subdomains,special,'|'.join(sorted(issues))


def open_db():
    OUT.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(OUT/'preparation_v2.sqlite3')
    c.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
      PRAGMA temp_store=FILE; PRAGMA cache_size=-65536;
      CREATE TABLE IF NOT EXISTS checkpoints(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE IF NOT EXISTS records(
        sample_id INTEGER PRIMARY KEY,file_id INTEGER,source_csv_row INTEGER,raw_url TEXT,
        original_label TEXT,label INTEGER,label_kind TEXT,source_name TEXT,source_family TEXT,
        original_source_label TEXT,source_record_id TEXT,source_date_raw TEXT,
        semantic_key TEXT,domain_group TEXT,registered_domain TEXT,icann_domain TEXT,
        domain_status TEXT,scheme_missing INTEGER,prior_status TEXT,prior_reason TEXT,prior_split TEXT,
        research_evidence INTEGER,flags INTEGER,url_length INTEGER,length_bucket INTEGER,
        entropy REAL,subdomain_count INTEGER,special_count INTEGER,syntax_issues TEXT,sample_hash TEXT);
      CREATE TABLE IF NOT EXISTS decisions(sample_id INTEGER PRIMARY KEY,status TEXT,reason TEXT,split TEXT);
      CREATE TABLE IF NOT EXISTS selected(sample_id INTEGER PRIMARY KEY,selection_rank INTEGER,selection_reason TEXT);
    ''')
    fingerprint={'version':'V2-1','seed':SEED,'cap':LIMIT,'domain_cap':DOMAIN_CAP,
        'previous_results_sha256':hashfile(OLD/'preparation_results.json'),
        'psl_sha256':hashfile(OLD/'evidence/public_suffix_list.dat'),
        'policy':'source labels accepted; extracted user assigned 0; new labels Training only',
        'core_sha256':hashfile(Path(__file__))}
    old=mark(c,'fingerprint')
    if old and old!=fingerprint:raise RuntimeError('V2 policy/code/input changed: preserve this run; do not overwrite it.')
    mark(c,'fingerprint',fingerprint);c.commit()
    atomic_json(OUT/'run_config_v2.json',fingerprint)
    return c


def import_records(c):
    if mark(c,'import_complete'):return
    prev=sqlite3.connect(f'file:{(OLD/"preparation.sqlite3").as_posix()}?mode=ro',uri=True)
    last=mark(c,'import_last_id') or 0
    query='''SELECT s.sample_id,s.file_id,s.source_csv_row,s.raw_url,s.original_label,s.source_name,
      s.source_family,s.original_source_label,s.source_record_id,s.source_date_raw,s.semantic_key,
      s.domain_group,s.registered_domain,s.icann_domain,s.domain_status,s.scheme_status,s.host,
      s.audit_syntax_issues,d.status,d.primary_reason,d.split FROM samples s JOIN decisions d USING(sample_id)
      WHERE s.sample_id>? ORDER BY s.sample_id'''
    batch=[]
    for row in prev.execute(query,(last,)):
        sid,fid,csvrow,raw,orig,src,fam,sl,srid,date,sem,group,reg,icann,dom,scheme,host,issues,prior,reason,split=row
        missing=int(scheme!='EXPLICIT_HTTP_S')
        label=0 if fid==2 else int(orig)
        kind='USER_ASSIGNED_LEGITIMATE' if fid==2 else 'SOURCE_ASSIGNED_LABEL'
        feats=diagnostics(raw,host,reg,missing,issues)
        random_hash=hashlib.sha256((SEED+'\0'+raw).encode()).hexdigest()
        batch.append((sid,fid,csvrow,raw,orig,label,kind,src,fam,sl,srid,date,sem,group,reg,icann,dom,
            missing,prior,reason,split,int(prior=='ACCEPTED'),*feats,random_hash))
        if len(batch)>=5000:
            c.executemany('INSERT INTO records VALUES ('+','.join('?'*30)+')',batch)
            mark(c,'import_last_id',sid);c.commit();batch.clear()
            atomic_json(OUT/'progress_v2.json',{'stage':'diagnostics','last_sample_id':sid})
        if sid%200000==0:print(f'V2 diagnostics: {sid:,}',flush=True)
    if batch:
        c.executemany('INSERT INTO records VALUES ('+','.join('?'*30)+')',batch)
        mark(c,'import_last_id',batch[-1][0])
    mark(c,'import_complete',True);c.commit();prev.close()


def eligibility(c):
    if mark(c,'eligibility_complete'):return
    print('Rechecking assigned-label conflicts, eligibility and reference-domain isolation',flush=True)
    c.executescript('''CREATE INDEX IF NOT EXISTS ix_sem_cover ON records(semantic_key,label,raw_url,source_name);
      CREATE INDEX IF NOT EXISTS ix_raw_cover ON records(raw_url,label,source_name);
      CREATE TABLE IF NOT EXISTS semantic_groups AS SELECT semantic_key,COUNT(*) n,COUNT(DISTINCT raw_url) variants,
        COUNT(DISTINCT source_name) sources,MIN(label) lo,MAX(label) hi FROM records GROUP BY semantic_key;
      CREATE UNIQUE INDEX IF NOT EXISTS ix_semgroups ON semantic_groups(semantic_key);
      CREATE TABLE IF NOT EXISTS exact_groups AS SELECT raw_url,COUNT(*) n,COUNT(DISTINCT source_name) sources,
        MIN(label) lo,MAX(label) hi FROM records GROUP BY raw_url;
      CREATE UNIQUE INDEX IF NOT EXISTS ix_exactgroups ON exact_groups(raw_url);
      CREATE TABLE IF NOT EXISTS reserved_domains AS SELECT DISTINCT domain_group FROM records
        WHERE research_evidence=1 AND prior_split<>'Training';
      CREATE UNIQUE INDEX IF NOT EXISTS ix_reserved ON reserved_domains(domain_group);
    ''')
    last=mark(c,'eligibility_last_id') or 0
    query='''SELECT r.sample_id,r.syntax_issues,r.domain_status,g.lo,g.hi FROM records r
       JOIN semantic_groups g USING(semantic_key) WHERE sample_id>? ORDER BY sample_id'''
    batch=[]
    for sid,issues,domain,lo,hi in c.execute(query,(last,)):
        reason='LABEL_CONFLICT_ALL_MEMBERS' if lo!=hi else 'STRUCTURAL_REVIEW' if issues else 'UNRESOLVED_DOMAIN' if domain!='RESOLVED' else ''
        batch.append((sid,'QUARANTINED' if reason else 'ELIGIBLE',reason or 'STRUCTURALLY_ELIGIBLE',None))
        if len(batch)>=5000:
            c.executemany('INSERT INTO decisions VALUES (?,?,?,?)',batch)
            mark(c,'eligibility_last_id',sid);c.commit();batch.clear()
    if batch:
        c.executemany('INSERT INTO decisions VALUES (?,?,?,?)',batch)
        mark(c,'eligibility_last_id',batch[-1][0]);c.commit()
    c.executescript('''CREATE TABLE IF NOT EXISTS representatives AS
      SELECT semantic_key,sample_id,raw_url FROM (
        SELECT r.semantic_key,r.sample_id,r.raw_url,ROW_NUMBER() OVER (
          PARTITION BY semantic_key ORDER BY research_evidence DESC,
          CASE WHEN label_kind='SOURCE_ASSIGNED_LABEL' THEN 0 ELSE 1 END,sample_id) rn
        FROM records r JOIN decisions d USING(sample_id) WHERE d.status='ELIGIBLE') WHERE rn=1;
      CREATE UNIQUE INDEX IF NOT EXISTS ix_reps ON representatives(semantic_key);
      UPDATE decisions SET status='EXCLUDED',reason=CASE WHEN
         (SELECT raw_url FROM records WHERE records.sample_id=decisions.sample_id)=
         (SELECT p.raw_url FROM records r JOIN representatives p USING(semantic_key) WHERE r.sample_id=decisions.sample_id)
         THEN 'EXACT_DUPLICATE' ELSE 'CONSERVATIVE_SEMANTIC_DUPLICATE' END
        WHERE status='ELIGIBLE' AND sample_id NOT IN(SELECT sample_id FROM representatives);
      UPDATE decisions SET status='QUARANTINED',reason='DOMAIN_RESERVED_FOR_DOCUMENTED_REFERENCE'
        WHERE status='ELIGIBLE' AND sample_id IN(SELECT sample_id FROM records JOIN reserved_domains USING(domain_group)
          WHERE NOT(research_evidence=1 AND prior_split<>'Training'));
      UPDATE decisions SET status='ACCEPTED',reason='DOCUMENTED_REFERENCE_RETAINED',
        split=(SELECT prior_split FROM records WHERE records.sample_id=decisions.sample_id)
        WHERE status='ELIGIBLE' AND sample_id IN(SELECT sample_id FROM records WHERE research_evidence=1 AND prior_split<>'Training');
      UPDATE decisions SET status='ACCEPTED',reason='TRAINING_SOURCE_OR_USER_ASSIGNED',split='Training'
        WHERE status='ELIGIBLE' AND sample_id IN(SELECT sample_id FROM records WHERE scheme_missing=0);
      CREATE INDEX IF NOT EXISTS ix_dec_status ON decisions(status,sample_id);
    ''')
    mark(c,'eligibility_complete',True);c.commit()


def select_schemeless(c):
    if mark(c,'selection_complete'):return
    if not mark(c,'pool_complete'):
        counts={name:c.execute('''SELECT COUNT(*) FROM records r JOIN decisions d USING(sample_id)
          WHERE status='ELIGIBLE' AND (flags & ?)<>0''',(1<<FEATURES.index(name),)).fetchone()[0] for name in PRIORITY}
        weights={1<<FEATURES.index(name):1/math.sqrt(n) for name,n in counts.items() if n}
        c.create_function('rarity',1,lambda flags:sum(w for bit,w in weights.items() if flags & bit),deterministic=True)
        c.executescript('''CREATE TABLE IF NOT EXISTS selection_pool AS
          SELECT sample_id,source_name,length_bucket,domain_group,flags,sample_hash,rarity(flags) rarity
          FROM records JOIN decisions USING(sample_id) WHERE status='ELIGIBLE';
          CREATE INDEX IF NOT EXISTS ix_pool_stratum ON selection_pool(source_name,length_bucket,rarity DESC,sample_hash);
          CREATE INDEX IF NOT EXISTS ix_pool_id ON selection_pool(sample_id);
        ''')
        mark(c,'pool_feature_availability',counts);mark(c,'pool_complete',True);c.commit()
    selected=set();domains=Counter();present=Counter()
    for sid,domain,flags in c.execute('SELECT sample_id,domain_group,flags FROM selected JOIN selection_pool USING(sample_id)'):
        selected.add(sid);domains[domain]+=1
        for name in PRIORITY:present[name]+=bool(flags & (1<<FEATURES.index(name)))
    def add(row,reason):
        sid,domain,flags=row
        if sid in selected or domains[domain]>=DOMAIN_CAP:return False
        selected.add(sid);domains[domain]+=1
        c.execute('INSERT INTO selected VALUES (?,?,?)',(sid,len(selected),reason))
        for name in PRIORITY:present[name]+=bool(flags & (1<<FEATURES.index(name)))
        return True
    counts=mark(c,'pool_feature_availability')
    if not mark(c,'rare_seed_complete'):
        for name in sorted(PRIORITY,key=lambda x:(counts[x],x)):
            target=min(25,counts[name])
            cur=c.execute('''SELECT sample_id,domain_group,flags FROM selection_pool WHERE flags & ?<>0
                ORDER BY rarity DESC,sample_hash''',(1<<FEATURES.index(name),))
            while present[name]<target and len(selected)<LIMIT:
                row=cur.fetchone()
                if row is None:break
                add(row,'rare_feature:'+name)
        mark(c,'rare_seed_complete',True);mark(c,'balanced_next',0);c.commit()
    strata=c.execute('SELECT DISTINCT source_name,length_bucket FROM selection_pool ORDER BY source_name,length_bucket').fetchall()
    cursors=[c.execute('''SELECT sample_id,domain_group,flags FROM selection_pool WHERE source_name=? AND length_bucket=?
        ORDER BY rarity DESC,sample_hash''',s) for s in strata]
    dead=set();idx=mark(c,'balanced_next') or 0
    while len(selected)<LIMIT and len(dead)<len(cursors):
        if idx not in dead:
            cur=cursors[idx]
            while True:
                row=cur.fetchone()
                if row is None:
                    dead.add(idx);break
                if add(row,'source_length_round_robin'):break
        idx=(idx+1)%len(cursors) if cursors else 0
        if len(selected) and len(selected)%5000==0:
            mark(c,'balanced_next',idx);c.commit()
            atomic_json(OUT/'progress_v2.json',{'stage':'schemeless_selection','selected':len(selected)})
    mark(c,'balanced_next',idx);c.commit()
    c.execute("UPDATE decisions SET status='ACCEPTED',reason='SELECTED_SCHEMELESS_TRAINING',split='Training' WHERE sample_id IN(SELECT sample_id FROM selected)")
    c.execute("UPDATE decisions SET status='RESERVE',reason='ELIGIBLE_SCHEMELESS_NOT_SELECTED' WHERE status='ELIGIBLE'")
    mark(c,'selection_complete',True);c.commit()


def export(c,name,query):
    if mark(c,'export_'+name) and (OUT/name).exists():return
    path=OUT/name;tmp=path.with_suffix('.csv.partial');cur=c.execute(query)
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow([x[0] for x in cur.description]);w.writerows(cur)
    tmp.replace(path);mark(c,'export_'+name,True);c.commit()


def summarize(c):
    def rows(q):return [list(row) for row in c.execute(q)]
    def scalar(q):return c.execute(q).fetchone()[0]
    r={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'PREPARED_PENDING_VALIDATION',
       'original_rows':scalar('SELECT COUNT(*) FROM records'),
       'dispositions':rows('SELECT status,reason,COUNT(*) FROM decisions GROUP BY status,reason'),
       'accepted_classes':rows("SELECT label,COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY label"),
       'trust_by_split':rows("SELECT split,label_kind,research_evidence,label,COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY split,label_kind,research_evidence,label"),
       'split_counts':rows("SELECT split,label,COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY split,label"),
       'prior_reason_transitions':rows('SELECT prior_reason,status,reason,COUNT(*) FROM records JOIN decisions USING(sample_id) GROUP BY prior_reason,status,reason'),
       'extracted_decisions':rows('SELECT status,reason,COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE file_id=2 GROUP BY status,reason'),
       'exact_groups':rows('SELECT COUNT(*),COALESCE(SUM(n-1),0),SUM(sources>1),SUM(lo<>hi) FROM exact_groups WHERE n>1'),
       'semantic_groups':rows('SELECT COUNT(*),COALESCE(SUM(n-1),0),SUM(variants>1),SUM(sources>1),SUM(lo<>hi) FROM semantic_groups WHERE n>1'),
       'conflict_rows':scalar('SELECT COALESCE(SUM(n),0) FROM semantic_groups WHERE lo<>hi'),
       'schemeless_original':scalar('SELECT COUNT(*) FROM records WHERE scheme_missing=1'),
       'schemeless_eligible_pool':scalar('SELECT COUNT(*) FROM selection_pool'),
       'schemeless_selected':scalar('SELECT COUNT(*) FROM selected'),
       'schemeless_reserve':scalar('SELECT COUNT(*) FROM records WHERE scheme_missing=1 AND sample_id NOT IN(SELECT sample_id FROM selected)'),
       'schemeless_reserve_reasons':rows("SELECT status,reason,COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE scheme_missing=1 AND sample_id NOT IN(SELECT sample_id FROM selected) GROUP BY status,reason"),
       'pool_feature_availability':mark(c,'pool_feature_availability'),
       'selected_feature_counts':{name:scalar(f'SELECT COUNT(*) FROM selection_pool JOIN selected USING(sample_id) WHERE flags & {1<<FEATURES.index(name)}<>0') for name in PRIORITY},
       'selected_sources_lengths':rows('SELECT source_name,length_bucket,COUNT(*) FROM selection_pool JOIN selected USING(sample_id) GROUP BY source_name,length_bucket'),
       'selected_domains':scalar('SELECT COUNT(DISTINCT domain_group) FROM selection_pool JOIN selected USING(sample_id)'),
       'selected_max_domain':scalar('SELECT MAX(n) FROM(SELECT COUNT(*) n FROM selection_pool JOIN selected USING(sample_id) GROUP BY domain_group)'),
       'domain_concentration_by_split':rows("SELECT split,MAX(n),SUM(n),COUNT(*) FROM (SELECT split,domain_group,COUNT(*) n FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' GROUP BY split,domain_group) GROUP BY split"),
       'top_training_domains':rows("SELECT domain_group,COUNT(*) n FROM records JOIN decisions USING(sample_id) WHERE split='Training' GROUP BY domain_group ORDER BY n DESC LIMIT 10"),
       'reference_removed':rows("SELECT prior_split,status,reason,COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE research_evidence=1 AND prior_split<>'Training' AND status<>'ACCEPTED' GROUP BY prior_split,status,reason")}
    weights=dict(c.execute("SELECT label,COUNT(*) FROM records JOIN decisions USING(sample_id) WHERE split='Training' GROUP BY label"))
    r['training_class_weights']={str(k):sum(weights.values())/(2*v) for k,v in weights.items()}
    r['overlap']={key:scalar(f"SELECT COUNT(*) FROM(SELECT {key} FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND {key}<>'' GROUP BY {key} HAVING COUNT(DISTINCT split)>1)") for key in ('raw_url','semantic_key','domain_group','registered_domain','icann_domain')}
    atomic_json(OUT/'preparation_results_v2.json',r)
    queries={
      'decision_manifest_v2.csv':'''SELECT sample_id,file_id,source_csv_row,original_label,label,label_kind,research_evidence,status,reason,split FROM records JOIN decisions USING(sample_id) ORDER BY sample_id''',
      'quarantine_manifest_v2.csv':'''SELECT sample_id,file_id,source_csv_row,raw_url,original_label,label,label_kind,syntax_issues,domain_status,reason FROM records JOIN decisions USING(sample_id) WHERE status='QUARANTINED' ORDER BY sample_id''',
      'selected_schemeless_10000.csv':'''SELECT selection_rank,r.sample_id,raw_url,label,label_kind,source_name,domain_group,url_length,flags,entropy,selection_reason FROM selected JOIN records r USING(sample_id) ORDER BY selection_rank''',
      'schemeless_reserve.csv':'''SELECT sample_id,raw_url,label,label_kind,source_name,domain_group,status,reason FROM records JOIN decisions USING(sample_id) WHERE scheme_missing=1 AND sample_id NOT IN(SELECT sample_id FROM selected) ORDER BY sample_id''',
      'exact_duplicate_manifest_v2.csv':'''SELECT sample_id,raw_url,label,source_name,g.n,g.sources,g.lo<>g.hi conflict,status,reason FROM records r JOIN exact_groups g USING(raw_url) JOIN decisions USING(sample_id) WHERE g.n>1 ORDER BY sample_id''',
      'semantic_duplicate_manifest_v2.csv':'''SELECT sample_id,raw_url,label,source_name,semantic_key,g.n,g.variants,g.sources,g.lo<>g.hi conflict,status,reason FROM records r JOIN semantic_groups g USING(semantic_key) JOIN decisions USING(sample_id) WHERE g.n>1 ORDER BY sample_id'''}
    for split in SPLITS:
        queries[split.lower().replace(' ','_')+'.csv']=f"SELECT sample_id,raw_url,label FROM records JOIN decisions USING(sample_id) WHERE status='ACCEPTED' AND split='{split}' ORDER BY sample_id"
    for name,q in queries.items():export(c,name,q)
    distribution(c)
    mark(c,'preparation_complete',True);c.commit()
    atomic_json(OUT/'progress_v2.json',{'stage':'prepared_pending_validation'})
    print(json.dumps({k:r[k] for k in ('accepted_classes','split_counts','schemeless_selected','schemeless_reserve','overlap')},indent=2),flush=True)


def distribution(c):
    # One streaming pass; all stats grouped by corpus and declared label, not fitted transformations.
    stats={};sources=Counter()
    for row in c.execute('''SELECT r.original_label,r.label,r.source_name,r.flags,r.url_length,r.length_bucket,
       r.entropy,r.subdomain_count,r.special_count,r.prior_status,d.status FROM records r JOIN decisions d USING(sample_id)'''):
        orig,label,source,flags,n,bucket,entropy,sub,special,prior,status=row
        cohorts=[('original',orig or 'UNLABELED')]
        if prior=='ACCEPTED':cohorts.append(('previous_v1',orig))
        if status=='ACCEPTED':cohorts.append(('v2',str(label)))
        for cohort,lab in cohorts:
            key=(cohort,lab)
            if key not in stats:stats[key]=Counter()
            s=stats[key];s['rows']+=1;s['length_sum']+=n;s['length_max']=max(s['length_max'],n)
            s['entropy_sum']+=entropy;s['subdomain_sum']+=sub;s['special_sum']+=special
            s['length_bin_'+str(bucket)]+=1
            s['entropy_bin_'+str(min(int(entropy),6))]+=1
            for i,f in enumerate(FEATURES):s[f]+=bool(flags & (1<<i))
            sources[(cohort,lab,source)]+=1
    with (OUT/'feature_distribution_v2.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['cohort','label','metric','value','denominator_rows'])
        for (cohort,lab),s in sorted(stats.items()):
            for key in FEATURES+[f'length_bin_{i}' for i in range(7)]+[f'entropy_bin_{i}' for i in range(7)]:
                w.writerow([cohort,lab,key,s[key],s['rows']])
            for name,value in [('url_length_mean',s['length_sum']/s['rows']),('url_length_max',s['length_max']),
                ('entropy_mean',s['entropy_sum']/s['rows']),('subdomains_mean',s['subdomain_sum']/s['rows']),('special_characters_mean',s['special_sum']/s['rows'])]:
                w.writerow([cohort,lab,name,value,s['rows']])
    with (OUT/'source_distribution_v2.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['cohort','label','source_name','rows'])
        w.writerows((*key,value) for key,value in sorted(sources.items()))


def main():
    c=open_db()
    if mark(c,'preparation_complete'):
        print('V2 already prepared; completed stages preserved.');c.close();return
    import_records(c);eligibility(c);select_schemeless(c);summarize(c)
    c.execute('PRAGMA wal_checkpoint(TRUNCATE)');c.close()


if __name__=='__main__':main()
