"""Stage 9F-A only: immutable, offline external candidate admission audit. No inference."""
import csv, hashlib, json, sqlite3, sys, zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
ATTACH=Path('C:/Users/gbnjn/Desktop/PhishGuard_Stage9F_A')
BOOK=ATTACH/'data/external_gold/Mapping_File(1).xlsx'
EXPECTED='e6dda6a21d925f8aba36090f295b08e9808a5dfe8dd3276bf8cd82022855f14a'
OUT=ROOT/'artifacts/evaluation/model_b_v3/external_gold/admission'
FROZEN=ROOT/'artifacts/feature_engineering/model_b_v3/extractors'
sys.path.insert(0,str(FROZEN))
from preparation_rules import PublicSuffixList,url_keys
from url_features import safe_normalize,URLFeatures,numeric_schema

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def digest(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()
def save(name,value):
    temp=OUT/(name+'.partial');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(OUT/name)
def ro(path):return sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True)
def csvout(name,headers,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,quoting=csv.QUOTE_ALL);w.writerow(headers);w.writerows(rows)

def integrity():
    cached={};failures=[];verified=[]
    def check(p,expected=None):
        p=p.resolve()
        if not p.is_file():failures.append({'file':str(p),'issue':'MISSING'});return
        if p not in cached:cached[p]=sha(p)
        if expected and cached[p]!=expected:failures.append({'file':str(p),'issue':'SHA256_MISMATCH','expected':expected,'actual':cached[p]})
    manifests=[ROOT/'artifacts/data_preparation/model_b_v3/output_manifest_v3.json',
      ROOT/'artifacts/feature_engineering/model_b_v3/input_manifest.json',
      ROOT/'artifacts/feature_engineering/model_b_v3/output_manifest_v3.json',
      ROOT/'artifacts/model_training/model_b_v3/final_model/final_manifest.json']
    for directory in ('calibration','query_defense','decision_system','evaluation'):
        manifests+=sorted((ROOT/'artifacts'/directory/'model_b_v3').rglob('manifest.json'))
    for p in manifests:
        if OUT in p.parents:continue
        if not p.exists():check(p);continue
        d=json.loads(p.read_text(encoding='utf-8-sig'));entries=d.get('files',d);n=0
        for name,meta in entries.items():
            if not isinstance(meta,dict) or 'sha256' not in meta:continue
            local=p.parent/name
            if not local.exists() and (ROOT/name).exists():local=ROOT/name
            check(local,meta['sha256']);n+=1
        for name,value in d.get('scripts',{}).items():check(ROOT/'scripts'/name,value)
        verified.append({'manifest':str(p.relative_to(ROOT)),'entries':n});print('Manifest checked:',str(p.relative_to(ROOT)),flush=True)
    for p in sorted((ROOT/'artifacts').rglob('*')):
        if p.is_file() and OUT not in p.parents and '__pycache__' not in p.parts and not p.name.endswith(('-wal','-shm')):check(p)
    for p in list(ROOT.glob('*.csv'))+list((ROOT/'scripts').glob('*.py'))+list(ATTACH.rglob('*')):
        if p.is_file():check(p)
    check(BOOK,EXPECTED)
    policy=ROOT/'artifacts/decision_system/model_b_v3/final_policy/final_policy_config.json'
    if policy.exists():
        d=json.loads(policy.read_text(encoding='utf-8-sig'))
        if not(d['low_risk_threshold']==5 and d['high_risk_threshold']==90 and d['alpha']==.05 and d['thresholds_frozen']):failures.append({'issue':'FROZEN_POLICY_MISMATCH'})
    stages=[]
    for p in sorted((ROOT/'artifacts').rglob('stage*report*.json')):
        if OUT in p.parents:continue
        d=json.loads(p.read_text(encoding='utf-8-sig'))
        if d.get('stage') in (4,5,'6A','6B',7,8,'9A','9B','9C','9D','9E'):
            stages.append({'report':str(p.relative_to(ROOT)),'stage':d['stage'],'reported_status':d.get('status'),'verification':'artifact/hash verification only; no evaluation rerun'})
    required={str(s) for s in (4,5,'6A','6B',7,8,'9A','9B','9C','9D','9E')}
    if required-{str(s['stage']) for s in stages}:failures.append({'issue':'STAGE_REPORTS_UNAVAILABLE','stages':sorted(required-{str(s['stage']) for s in stages})})
    save('input_hashes_before.json',{str(p):{'sha256':h,'bytes':p.stat().st_size} for p,h in cached.items()})
    save('previous_stages_verification.json',{'manifests':verified,'stages':stages,'failures':failures,
      'frozen_thresholds':[5,90],'alpha':.05,'README_is_stale':True,'GSB_permanently_removed_by_current_user_instruction':True,
      'historical_GSB_references_retained_not_operationalized':True})
    return cached,failures

def read_book():
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'};records=[];sheets=[]
    with zipfile.ZipFile(BOOK) as z:
        if sum(i.file_size for i in z.infolist())>256*1024**2:raise RuntimeError('WORKBOOK_UNCOMPRESSED_LIMIT')
        for name in z.namelist():
            if name.endswith('.xml') and b'<!DOCTYPE' in z.read(name):raise RuntimeError('XML_DTD_REJECTED')
        ss=[''.join(t.text or '' for t in x.findall('.//s:t',ns)) for x in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        links=sum(1 for name in z.namelist() if name.endswith('.rels') for e in ET.fromstring(z.read(name)) if e.get('TargetMode')=='External')
        wb=ET.fromstring(z.read('xl/workbook.xml'));rels={e.get('Id'):e.get('Target') for e in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        def cell(c):
            if c.find('s:f',ns) is not None:return '='+str(c.find('s:f',ns).text or ''),'formula'
            v=c.find('s:v',ns);kind=c.get('t','n')
            if kind=='s':return ss[int(v.text)],'string'
            if kind=='inlineStr':return ''.join(t.text or '' for t in c.findall('.//s:t',ns)),'string'
            return v.text if v is not None else '',kind
        for sheet in wb.findall('s:sheets/s:sheet',ns):
            target=rels[sheet.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')]
            part=target.lstrip('/') if target.startswith('/') else 'xl/'+target
            root=ET.fromstring(z.read(part));rows=root.findall('s:sheetData/s:row',ns)
            header={c.get('r').rstrip('0123456789'):cell(c)[0] for c in rows[0]}
            sheets.append({'sheet':sheet.get('name'),'header':header,'data_rows':len(rows)-1,'formula_cells':len(root.findall('.//s:f',ns)),'hidden':sheet.get('state','visible')})
            assert header=={'A':'serial_number','B':'url','C':'label'},'Unrecognized workbook schema; no guess permitted'
            for row in rows[1:]:
                values={c.get('r').rstrip('0123456789'):cell(c) for c in row}
                raw,typ=values.get('B',('','missing'));lab,ltyp=values.get('C',('','missing'))
                records.append({'id':len(records)+1,'sheet':sheet.get('name'),'row':int(row.get('r')),'serial':values.get('A',('',''))[0],
                    'raw':raw,'label':lab,'url_type':typ,'label_type':ltyp})
        properties={e.tag.split('}')[-1]:e.text for e in ET.fromstring(z.read('docProps/core.xml'))}
    return records,{'sheets':sheets,'external_hyperlink_relationships_not_followed':links,'properties_not_collection_dates':properties,'formula_execution':False}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'stage9f_admission_report.json').exists():raise RuntimeError('Previous report exists; will not overwrite')
    before,failures=integrity()
    if failures:
        save('stage9f_admission_report.json',{'status':'BLOCKED_INTEGRITY_FAIL_CLOSED','failures':failures,'inference_started':False})
        (OUT/'STAGE_9F_ADMISSION_REPORT.md').write_text('# Stage 9F-A\n\nBLOCKED_INTEGRITY_FAIL_CLOSED. See previous_stages_verification.json. No candidates admitted and no inference performed.\n',encoding='utf-8')
        print('BLOCKED_INTEGRITY_FAIL_CLOSED',flush=True);return
    data,book=read_book();psl=PublicSuffixList(FROZEN/'public_suffix_list.dat');extractor=URLFeatures(FROZEN/'public_suffix_list.dat')
    c=sqlite3.connect(OUT/'admission.sqlite3');c.executescript('''
      CREATE TABLE IF NOT EXISTS candidates(id INTEGER PRIMARY KEY,sheet TEXT,sheet_row INTEGER,serial TEXT,raw_url TEXT,source_label TEXT,
        raw_hash TEXT,normalized TEXT,semantic TEXT,domain_group TEXT,domain_status TEXT,issues TEXT);
      CREATE TABLE IF NOT EXISTS keys(id INTEGER,kind TEXT,value TEXT,label TEXT);
      CREATE INDEX IF NOT EXISTS ix_keys ON keys(kind,value);
      CREATE TABLE IF NOT EXISTS reference_hits(cohort TEXT,kind TEXT,value TEXT,reference_label TEXT,source TEXT,rows INTEGER);
      CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY,url_independent INTEGER,domain_independent INTEGER,reasons TEXT);
    ''')
    assert c.execute('SELECT COUNT(*) FROM candidates').fetchone()[0]==0,'Nonempty unfinished audit: preserve it; do not overwrite'
    fields=list(numeric_schema()['structural']);dist=defaultdict(Counter);lengths=defaultdict(list);lookup=defaultdict(set)
    for r in data:
        raw=r['raw'];lab=r['label'];issues=[]
        if not raw:issues.append('MISSING_URL')
        if r['url_type']!='string':issues.append('URL_NOT_LITERAL_TEXT')
        if lab not in ('0','1') or r['label_type']=='formula':issues.append('INVALID_OR_FORMULA_LABEL')
        keys=url_keys(raw,psl);norm=safe_normalize(raw)
        if keys[-1]!='RESOLVED':issues.append('UNRESOLVED_DOMAIN')
        if keys[0]!='EXPLICIT_HTTP_S' and '://' in raw:issues.append('UNSUPPORTED_SCHEME')
        structural,_,_=extractor.numeric(raw)
        for name,val in zip(fields,structural):
            if val:dist[lab][name+'_nonzero']+=1
        lengths[lab].append(len(raw))
        if structural[fields.index('raw_parser_error')]:issues.append('PARSE_ERROR')
        if structural[fields.index('invalid_percent_count')]:issues.append('INVALID_PERCENT_ENCODING')
        row=(r['id'],r['sheet'],r['row'],r['serial'],raw,lab,digest(raw),norm,keys[5],keys[4],keys[-1],'|'.join(issues))
        c.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',row)
        for kind,value in [('raw_url',raw),('raw_hash',digest(raw)),('normalized_url',norm),('semantic_key',keys[5]),('domain_group',keys[4])]:
            if value:
                c.execute('INSERT INTO keys VALUES (?,?,?,?)',(r['id'],kind,value,lab));lookup[kind].add(value)
    c.commit();print('Candidate strings parsed; no URLs printed.',flush=True)
    counts={};sources=Counter();missing=[]
    def compare(cohort,iterator):
        hits=Counter();n=0;unresolved=0
        for raw,lab,source,semantic,domain in iterator:
            n+=1;norm=safe_normalize(raw)
            if semantic is None:
                parsed=url_keys(raw,psl);semantic=parsed[5];domain=parsed[4]
            unresolved+=not bool(domain);sources[(cohort,source,str(lab))]+=1
            for kind,value in [('raw_url',raw),('raw_hash',digest(raw)),('normalized_url',norm),('semantic_key',semantic),('domain_group',domain)]:
                if value and value in lookup[kind]:hits[(kind,value,str(lab),source)]+=1
        c.executemany('INSERT INTO reference_hits VALUES (?,?,?,?,?,?)',((cohort,*key,value) for key,value in hits.items()));c.commit()
        counts[cohort]={'rows':n,'unresolved_domains':unresolved};print('Compared reference cohort:',cohort,n,flush=True)
    dbpath=ROOT/'artifacts/data_preparation/model_b_v3/preparation_v3.sqlite3'
    db=ro(dbpath);db.execute('PRAGMA cache_size=-65536')
    splitnames=['training','validation','sigmoid_calibration','mondrian_calibration','testing']
    for i,name in enumerate(splitnames):
        compare(name,db.execute('SELECT raw_url,label,source_name,semantic_key,domain_group FROM dataset WHERE split_index=? ORDER BY sample_id',(i,)))
    db.close()
    for name,urlcol,sourcecol in [('PhishGuard_Phishing_enriched_468253.csv','url','source'),('combined_candidate_inventory_1004229.csv','raw_url','source_dataset'),('original_extracted_candidates.csv','url','source')]:
        path=ROOT/name
        if not path.exists():missing.append(name);continue
        with path.open(encoding='utf-8-sig',newline='') as stream:
            compare('inventory:'+name,((r[urlcol],r.get('label','UNKNOWN'),r.get(sourcecol,'UNKNOWN'),None,None) for r in csv.DictReader(stream)))
    c.execute('CREATE INDEX ix_hits ON reference_hits(kind,value)');c.commit()
    overlaps=list(c.execute('''SELECT h.cohort,k.kind,k.label,h.reference_label,COUNT(DISTINCT k.id),SUM(h.rows)
       FROM keys k JOIN reference_hits h USING(kind,value) GROUP BY h.cohort,k.kind,k.label,h.reference_label'''))
    csvout('overlap_by_split_class.csv',['reference_cohort','match_type','candidate_source_label','reference_label','candidate_rows','reference_pair_count'],overlaps)
    csvout('reference_source_distribution.csv',['cohort','source','label','rows'],((*k,v) for k,v in sorted(sources.items())))
    internal_conflict={r[0] for r in c.execute("SELECT DISTINCT id FROM keys WHERE kind IN ('raw_url','normalized_url','semantic_key') AND (kind,value) IN (SELECT kind,value FROM keys GROUP BY kind,value HAVING COUNT(DISTINCT label)>1)")}
    groups={kind:c.execute('SELECT COUNT(*) FROM (SELECT value FROM keys WHERE kind=? GROUP BY value HAVING COUNT(*)>1)',(kind,)).fetchone()[0] for kind in lookup}
    url_seen=set();normalized_seen=set();semantic_seen=set();url_eligible=[];strict=[];excluded=[]
    for r in c.execute('SELECT * FROM candidates ORDER BY id').fetchall():
        sid,sheet,rownum,serial,raw,lab,rawhash,norm,semantic,domain,status,issues=r
        reasons=list(filter(None,issues.split('|')))
        if sid in internal_conflict:reasons.append('INTERNAL_LABEL_CONFLICT')
        if raw in url_seen or norm in normalized_seen or semantic in semantic_seen:reasons.append('DUPLICATE_LATER_ROW')
        url_seen.add(raw);normalized_seen.add(norm);semantic_seen.add(semantic)
        matches=list(c.execute('SELECT DISTINCT h.cohort,k.kind,h.reference_label FROM keys k JOIN reference_hits h USING(kind,value) WHERE k.id=?',(sid,)))
        url_matches=[m for m in matches if m[1]!='domain_group']
        if url_matches:reasons.append('URL_OVERLAP_WITH_EXISTING_DATA')
        if any(m[2] in ('0','1') and m[2]!=lab for m in url_matches):reasons.append('CROSS_LABEL_DISAGREEMENT_PROVISIONAL_MAPPING')
        if missing:reasons.append('REFERENCE_INVENTORY_UNAVAILABLE')
        eligible=not reasons
        if eligible:url_eligible.append(sid)
        if any(m[1]=='domain_group' for m in matches):reasons.append('DOMAIN_OVERLAP_WITH_EXISTING_DATA')
        independent=not reasons
        if independent:strict.append(sid)
        else:excluded.append(sid)
        c.execute('INSERT INTO decisions VALUES (?,?,?,?)',(sid,int(eligible),int(independent),'|'.join(sorted(set(reasons)))))
    c.commit()
    header=['candidate_id','sheet','sheet_row','serial_number','raw_url','source_label','raw_sha256','normalized_url','semantic_key','domain_group','domain_status','parse_issues','url_independent','domain_independent','exclusion_reasons']
    query='SELECT a.*,d.url_independent,d.domain_independent,d.reasons FROM candidates a JOIN decisions d ON a.id=d.id'
    for name,condition in [('candidate_audit.csv',''),('eligible_url_independent.csv',' WHERE url_independent=1'),('eligible_strict_domain_independent.csv',' WHERE domain_independent=1'),('excluded_quarantine.csv',' WHERE domain_independent=0')]:
        csvout(name,header,c.execute(query+condition+' ORDER BY a.id'))
    assert len(strict)+len(excluded)==len(data)
    assert not c.execute('SELECT 1 FROM decisions WHERE domain_independent=1 AND url_independent=0').fetchone()
    summary={'status':'READY_FOR_USER_REVIEW','stage':'9F-A','workbook_sha256':EXPECTED,'candidate_rows':len(data),
       'source_labels':dict(Counter(r['label'] for r in data)),'internal_duplicate_groups':groups,'internal_conflict_rows':len(internal_conflict),
       'url_independent_unique_candidates':len(url_eligible),'strict_domain_independent_unique_candidates':len(strict),
       'excluded_from_strict_cohort':len(excluded),'cohort_class_counts':list(c.execute('SELECT url_independent,domain_independent,source_label,COUNT(*) FROM candidates JOIN decisions ON candidates.id=decisions.id GROUP BY 1,2,3')),
       'exclusion_reason_combinations':list(c.execute('SELECT reasons,COUNT(*) FROM decisions WHERE domain_independent=0 GROUP BY reasons')),
       'reference_counts':counts,'missing_references':missing,'source_label_semantics_verified':False,'gold_approved':False,
       'inference_performed':False,'thresholds':[5,90],'alpha':.05,'GSB_permanently_excluded':True}
    save('candidate_workbook_audit.json',book)
    save('structural_distributions.json',{'by_source_label':dict(dist),'lengths':{lab:{'count':len(v),'min':min(v),'max':max(v),'mean':sum(v)/len(v),'at_least_200':sum(x>=200 for x in v)} for lab,v in lengths.items()},'definitions':numeric_schema()['structural']})
    save('label_reliability.json',{'provenance':'User attachment described as original CompPhish candidate; no source publication, label codebook or row-level security evidence supplied.',
       'source_labels':dict(Counter(r['label'] for r in data)),'mapping':'Numeric labels preserved. 0=Legitimate/1=Phishing used only provisionally for cross-label comparisons; not verified from source documentation.',
       'collection_dates':'Unavailable. Workbook created/modified timestamps are document metadata, not per-URL collection or verification dates.',
       'shared_upstream_source_independence':'Unknown. Direct overlaps measured; absence of overlap does not prove distinct upstream collection. No external source research was performed.',
       'gold_admission':'Not approved; label semantics and provenance require review before inference.'})
    after={};changed=[]
    for path,oldhash in before.items():
        current=sha(path) if path.exists() else None;after[str(path)]={'sha256':current,'unchanged':current==oldhash}
        if current!=oldhash:changed.append(str(path))
    save('input_hashes_after.json',after)
    if changed:summary['status']='BLOCKED_INTEGRITY_FAIL_CLOSED';summary['changed_files']=changed
    summary['protected_files_unchanged']=len(before)-len(changed)
    save('stage9f_admission_report.json',summary)
    protocol='''# Stage 9F-A admission protocol

Offline audit only. No training, fitting, model loading, prediction, calibration, ACI or threshold changes. Frozen thresholds 5/90 and alpha 0.05. Google Safe Browsing permanently excluded.

The attachment workbook is read in place because the project-local input path is absent. No original workbook is copied, edited or rewritten. Typed OOXML values are read without formula evaluation or hyperlink navigation. CSV raw fields remain literal text; do not execute or auto-interpret them in spreadsheet software.

Reuse frozen V3 URL parsing, semantic keys, safe normalization and PSL. Compare every candidate against all five approved splits and all available original inventories using literal URL, SHA-256, safe-normalized URL, semantic key, and conservative ICANN domain group. Raw and SHA matches are distinct reported tests, not additive counts. Cross-label disagreements are provisional pending the source label codebook. Domain-level mixed labels alone do not imply conflicting URL labels.

Quarantine unresolved mappings, missing/nonliteral URLs, unsupported schemes, parse errors, invalid percent escapes, missing/nonbinary labels, all members of internal label-conflict groups, later exact/normalized/semantic duplicates, and URL overlaps. Keep earliest worksheet row for same-label duplicates. URL-independent candidates may still share domains. Strict candidates exclude every domain overlap with any compared corpus. No balancing, synthetic URLs, protocol additions or prediction-based selection. Technical eligibility is not Gold approval.

No supplied document establishes collection dates, independent label verification, or upstream-source independence. Original inventory missing labels remain UNKNOWN, not automatically legitimate. Stage 9E is an offline simulation, not operational ACI validation. Historical GSB references are retained as immutable artifacts, not used.

Protocol deviation: an initial exploratory console command accidentally emitted raw URL values after treating column B as labels. No URLs were visited; subsequent code/logs emit only metadata/counts. This pre-audit disclosure cannot be undone and is not represented as compliance with the no-raw-console rule.
'''
    (OUT/'ADMISSION_PROTOCOL.md').write_text(protocol,encoding='utf-8')
    lines=['# Stage 9F-A — External candidate admission audit','',summary['status'],'',
      f"Workbook rows: {len(data):,}. Source label 0: {summary['source_labels'].get('0',0):,}; source label 1: {summary['source_labels'].get('1',0):,}.",'',
      f'URL-independent unique candidates: {len(url_eligible):,}. Strictly domain-independent unique candidates: {len(strict):,}. Excluded from strict cohort: {len(excluded):,}.','',
      'These are candidates, not an approved Gold set. Numeric label semantics, collection dates, independent verification and upstream provenance are not established by the supplied documentation.','',
      '## Verification of prior work','',f"Protected files unchanged: {summary['protected_files_unchanged']:,}. Existing manifests and stage reports were checked, without rerunning training or evaluations. See previous_stages_verification.json for exact stage statuses and hashes. Stage 9E remains retrospective simulation; operational ACI and independent Gold evaluation remain pending.",'',
      '## Cohorts by source label','', '| URL independent | Domain independent | Source label | Rows |','|---|---|---|---|']
    lines += ['| '+' | '.join(map(str,row))+' |' for row in summary['cohort_class_counts']]
    lines += ['', '## Limitations and files','',
      'See candidate_workbook_audit.json, structural_distributions.json, overlap_by_split_class.csv, reference_source_distribution.csv and label_reliability.json. Match counts by type overlap and must not be added. The source remains in the attachment directory, byte-for-byte unchanged; the project-local workbook path was unavailable.','',
      'Raw strings are preserved only as data in candidate CSVs/SQLite. ADMISSION_PROTOCOL.md records the initial accidental raw-console disclosure; links were never followed. No live URL access or external inference occurred.','',
      'Frozen policy: thresholds 5 and 90; alpha 0.05. Google Safe Browsing is permanently removed from the current plan. Historical reports were not edited.','',
      '**STOP: wait for explicit user approval before Stage 9F-B.**','']
    (OUT/'STAGE_9F_ADMISSION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8');c.close()
    save('sha256_manifest.json',{'files':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='sha256_manifest.json'},'script_sha256':sha(Path(__file__))})
    if not changed:print('STAGE_9F_ADMISSION_AUDIT_COMPLETED\nREADY_FOR_USER_REVIEW',flush=True)
    else:print('BLOCKED_INTEGRITY_FAIL_CLOSED',flush=True)

if __name__=='__main__':main()
