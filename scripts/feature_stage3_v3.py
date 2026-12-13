"""Resumable Training-only fit and sparse transforms. No estimator/model training."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.stage3_runtime'))
import array
import csv
import functools
import hashlib
import inspect
import json
import math
import shutil
import sqlite3
from datetime import datetime,timezone
import numpy as np
import scipy
from scipy import sparse
import psutil
from url_features import URLFeatures,safe_normalize,word_counts,char_counts,numeric_schema,BRANDS
from prepare_model_b import hashfile,atomic_json

SOURCE=ROOT/'artifacts/data_preparation/model_b_v3'
OUT=ROOT/'artifacts/feature_engineering/model_b_v3'
PSL=ROOT/'artifacts/data_preparation/model_b/evidence/public_suffix_list.dat'
SPLITS={'training':('training.csv',480152),'validation':('validation.csv',77468),
 'sigmoid_calibration':('sigmoid_calibration.csv',77458),
 'mondrian_calibration':('mondrian_conformal_calibration.csv',77532),'testing':('testing.csv',77493)}
BLOCKS=['word','character','structural','entropy','brand']
WEIGHTS={name:1.0 for name in BLOCKS}
BATCH=5000


def telemetry(stage,**extra):
    proc=psutil.Process();mem=proc.memory_info();vm=psutil.virtual_memory();disk=shutil.disk_usage(OUT)
    row={'utc':datetime.now(timezone.utc).isoformat(),'stage':stage,'rss_bytes':mem.rss,
      'os_peak_working_set_bytes':getattr(mem,'peak_wset',mem.rss),'available_ram_bytes':vm.available,
      'disk_free_bytes':disk.free,**extra}
    with (OUT/'resource_usage.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    if vm.available<512*1024**2:raise RuntimeError('Less than 512 MiB RAM available; checkpoints preserved. No reduction.')
    if disk.free<1024**3:raise RuntimeError('Less than 1 GiB disk free; checkpoint preserved. No features dropped.')


def state(c,key,value=None):
    if value is None:
        row=c.execute('SELECT value FROM state WHERE key=?',(key,)).fetchone()
        return json.loads(row[0]) if row else None
    c.execute('INSERT OR REPLACE INTO state VALUES (?,?)',(key,json.dumps(value)))


def configuration():
    return {'architecture':'PhishGuard B3-ACI-QD','model':'B','stage':3,'version':3,
      'batch_rows':BATCH,'dtype':'float32','word_ngram_range':[1,1],'word_token_pattern':'%HH or Unicode letters/digits; single characters retained; path case retained',
      'character_ngram_range':[3,5],'min_document_frequency':1,'max_features':None,
      'term_frequency':'raw count; no IDF; per-block row L2','numeric_scaler':'Training max-absolute; zero maximum uses divisor 1; no clipping',
      'numeric_block_normalization':'row L2 after scaling','fusion':'ordered weighted sparse concatenation; no final row normalization',
      'weights':WEIGHTS,'brand_lexicon':BRANDS,'brand_lexicon_basis':'fixed lexical prior, not data-derived or ownership-verified',
      'safe_normalization':'ASCII scheme/hostname case only; preserve raw text and all other components',
      'psl_sha256':hashfile(PSL),'fit_input':'training.csv only','no_rare_feature_filter':True,
      'dependencies':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'psutil':psutil.__version__},
      'code_sha256':{name:hashfile(ROOT/'scripts'/name) for name in ('feature_stage3_v3.py','url_features.py','preparation_rules.py')}}


def verify_inputs():
    saved=OUT/'input_manifest.json'
    if saved.exists():
        result=json.loads(saved.read_text(encoding='utf-8'))
        for name,meta in result['files'].items():assert hashfile(ROOT/name)==meta['sha256'],name
        return result
    previous=json.loads((SOURCE/'input_manifest_v3.json').read_text(encoding='utf-8'))['files']
    for name,meta in previous.items():assert hashfile(ROOT/name)==meta['sha256'],name
    outputs=json.loads((SOURCE/'output_manifest_v3.json').read_text(encoding='utf-8'))['files']
    for name,meta in outputs.items():assert hashfile(SOURCE/name)==meta['sha256'],name
    db=sqlite3.connect(f'file:{(SOURCE/"preparation_v3.sqlite3").as_posix()}?mode=ro',uri=True)
    db.execute('PRAGMA cache_size=-65536')
    assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    assert dict(db.execute('SELECT label,COUNT(*) FROM records GROUP BY label'))=={0:417522,1:372581}
    counts={}
    for split,(key,(filename,n)) in enumerate(SPLITS.items()):
        expected=iter(db.execute('SELECT sample_id,raw_url,label FROM dataset WHERE split_index=? ORDER BY sample_id',(split,)))
        count=0
        with (SOURCE/filename).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);assert reader.fieldnames==['sample_id','raw_url','label']
            for row in reader:
                assert (int(row['sample_id']),row['raw_url'],int(row['label']))==next(expected)
                count+=1
        assert next(expected,None) is None and count==n
        counts[key]=count
    db.close()
    protected=dict(previous)
    for path in SOURCE.rglob('*'):
        if path.is_file() and not path.name.endswith(('-wal','-shm')):
            protected[str(path.relative_to(ROOT))]={'sha256':hashfile(path),'bytes':path.stat().st_size}
    result={'verified_utc':datetime.now(timezone.utc).isoformat(),'counts':counts,
       'csv_matches_v3_sqlite':True,'earlier_protected_hashes_verified':len(previous),
       'training_inputs':'V3 CSV exclusively; prior learned artifacts only hashed for preservation, never loaded',
       'files':protected}
    atomic_json(saved,result);return result


def verify_checkpoints():
    path=OUT/'progress.sqlite3'
    verified=0
    if path.exists():
        c=sqlite3.connect(f'file:{path.as_posix()}?mode=ro',uri=True)
        assert c.execute('PRAGMA quick_check').fetchone()[0]=='ok'
        if c.execute("SELECT 1 FROM sqlite_master WHERE name='batches'").fetchone():
            ends={}
            for split,start,stop,msha,csha in c.execute('SELECT split,start,stop,matrix_sha256,mapping_sha256 FROM batches ORDER BY split,start'):
                assert start==ends.get(split,0)
                base=OUT/'batches'/split/f'{start:09d}'
                assert hashfile(base.with_suffix('.npz'))==msha
                assert hashfile(base.with_suffix('.csv'))==csha
                ends[split]=stop;verified+=1
        c.close()
    fitfile=OUT/'fit_manifest.json'
    if fitfile.exists():
        f=json.loads(fitfile.read_text())
        assert hashfile(OUT/'vocabularies.sqlite3')==f['vocab_sha256']
        assert hashfile(OUT/'numeric_scalers.json')==f['scaler_sha256']
    telemetry('checkpoints_verified',batches=verified)


def batches(filename,start=0):
    with (SOURCE/filename).open(encoding='utf-8-sig',newline='') as f:
        batch=[];offset=start
        for i,row in enumerate(csv.DictReader(f)):
            if i<start:continue
            if not batch and psutil.virtual_memory().available<1024**3:raise RuntimeError('Less than 1 GiB available RAM before batch; checkpoints preserved.')
            batch.append(row)
            if len(batch)==BATCH:
                yield offset,batch;offset+=len(batch);batch=[]
        if batch:yield offset,batch


def fit():
    c=sqlite3.connect(OUT/'vocabularies.sqlite3')
    c.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA cache_size=-131072;
       PRAGMA temp_store=FILE; CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY,value TEXT);
       CREATE TABLE IF NOT EXISTS word_terms(term TEXT PRIMARY KEY) WITHOUT ROWID;
       CREATE TABLE IF NOT EXISTS character_terms(term TEXT PRIMARY KEY) WITHOUT ROWID;''')
    if state(c,'fit_complete'):
        c.close();return
    extractor=URLFeatures(PSL)
    last=state(c,'fit_rows') or 0
    maximum=np.asarray(state(c,'max_abs') or [0.0]*sum(map(len,numeric_schema().values())),dtype=np.float64)
    for offset,rows in batches('training.csv',last):
        wt=set();ct=set()
        for row in rows:
            raw=row['raw_url'] # No label, source or sample_id is supplied to feature fitting.
            norm=safe_normalize(raw)
            wt.update(word_counts(norm));ct.update(char_counts(norm))
            values=sum(extractor.numeric(raw),[])
            maximum=np.maximum(maximum,np.abs(np.asarray(values,dtype=np.float64)))
        c.executemany('INSERT OR IGNORE INTO word_terms VALUES (?)',((x,) for x in sorted(wt)))
        c.executemany('INSERT OR IGNORE INTO character_terms VALUES (?)',((x,) for x in sorted(ct)))
        state(c,'max_abs',maximum.tolist());state(c,'fit_rows',offset+len(rows));c.commit()
        telemetry('fit',rows=offset+len(rows),word_terms_batch=len(wt),character_terms_batch=len(ct))
        if (offset+len(rows))%50000==0:print(f'Fit: {offset+len(rows):,} Training rows',flush=True)
    assert state(c,'fit_rows')==480152
    c.executescript('''CREATE TABLE IF NOT EXISTS word_vocab(id INTEGER PRIMARY KEY,term TEXT UNIQUE);
       CREATE TABLE IF NOT EXISTS character_vocab(id INTEGER PRIMARY KEY,term TEXT UNIQUE);
       INSERT OR IGNORE INTO word_vocab SELECT ROW_NUMBER() OVER(ORDER BY term)-1,term FROM word_terms;
       INSERT OR IGNORE INTO character_vocab SELECT ROW_NUMBER() OVER(ORDER BY term)-1,term FROM character_terms;''')
    sizes={'word':c.execute('SELECT COUNT(*) FROM word_vocab').fetchone()[0],
           'character':c.execute('SELECT COUNT(*) FROM character_vocab').fetchone()[0],
           **{name:len(defs) for name,defs in numeric_schema().items()}}
    scales=np.where(maximum>0,maximum,1.0)
    atomic_json(OUT/'numeric_scalers.json',{'fit_rows':480152,'fit_scope':'Training only',
       'max_abs':maximum.tolist(),'divisors':scales.tolist(),'zero_max_retained':[i for i,v in enumerate(maximum) if v==0]})
    offset=0;blocks={}
    for name in BLOCKS:
        blocks[name]={'offset':offset,'size':sizes[name],'weight':WEIGHTS[name]};offset+=sizes[name]
    schema={'n_features':offset,'blocks':blocks,'dtype':'float32','numeric_definitions':numeric_schema(),
       'word_definition':'One column per Training unigram; count then L2; no IDF.',
       'character_definition':'One column per Training character ngram (3,4,5); count then L2; no IDF.',
       'unseen_text_policy':'Ignore OOV terms without changing vocabulary; normalize known counts.',
       'zero_variance_policy':'Retain every fixed numeric/brand column, including all-zero Training columns.'}
    atomic_json(OUT/'feature_schema.json',schema)
    # Stream millions of names without constructing a giant Python/JSON list.
    for name in ('word','character'):
        with (OUT/(name+'_vocabulary.json')).open('w',encoding='utf-8') as f:
            f.write('{');first=True
            for idx,term in c.execute(f'SELECT id,term FROM {name}_vocab ORDER BY id'):
                if not first:f.write(',\n')
                f.write(json.dumps(term,ensure_ascii=False)+':'+str(idx));first=False
            f.write('}\n')
    with (OUT/'feature_names.json').open('w',encoding='utf-8') as f:
        f.write('[');first=True
        for name in BLOCKS:
            values=(term for (term,) in c.execute(f'SELECT term FROM {name}_vocab ORDER BY id')) if name in ('word','character') else iter(numeric_schema()[name])
            for term in values:
                if not first:f.write(',\n')
                f.write(json.dumps(name+'::'+term,ensure_ascii=False));first=False
        f.write(']\n')
    state(c,'fit_complete',True);c.commit();c.execute('PRAGMA wal_checkpoint(TRUNCATE)');c.close()
    atomic_json(OUT/'fit_manifest.json',{'fit_scope':'Training only','fit_rows':480152,
       'training_csv_sha256':hashfile(SOURCE/'training.csv'),'vocab_sha256':hashfile(OUT/'vocabularies.sqlite3'),
       'scaler_sha256':hashfile(OUT/'numeric_scalers.json'),'block_sizes':sizes,
       'labels_used':False,'validation_or_calibration_or_testing_fit':False})
    print('Fit complete: '+json.dumps(sizes),flush=True)


class FrozenTransformer:
    def __init__(self,folder=OUT,psl_path=PSL):
        self.folder=Path(folder);self.schema=json.loads((self.folder/'feature_schema.json').read_text(encoding='utf-8'))
        self.c=sqlite3.connect(f'file:{(self.folder/"vocabularies.sqlite3").as_posix()}?mode=ro',uri=True)
        self.c.execute('PRAGMA cache_size=-65536')
        self.extractor=URLFeatures(psl_path)
        self.divisors=np.asarray(json.loads((self.folder/'numeric_scalers.json').read_text())['divisors'],dtype=np.float64)
        estimate=sum(self.schema['blocks'][n]['size'] for n in ('word','character'))*200
        self.lookup_mode='memory_dictionary' if estimate<psutil.virtual_memory().available*0.45 else 'disk_cached'
        self.vocabs={}
        if self.lookup_mode=='memory_dictionary':
            for name in ('word','character'):self.vocabs[name]={term:idx for idx,term in self.c.execute(f'SELECT id,term FROM {name}_vocab')}
    @functools.lru_cache(maxsize=200000)
    def disk_id(self,name,term):
        row=self.c.execute(f'SELECT id FROM {name}_vocab WHERE term=?',(term,)).fetchone()
        return row[0] if row else -1
    def transform(self,raw_urls):
        index_dtype=np.int32 if self.schema['n_features']<2**31 else np.int64
        data=array.array('f');indices=array.array('i' if index_dtype==np.int32 else 'q');indptr=array.array('q',[0]);block_nnz={k:0 for k in BLOCKS}
        stats={'word_oov':0,'word_total':0,'character_oov':0,'character_total':0}
        for raw in raw_urls:
            norm=safe_normalize(raw)
            for name,counts in (('word',word_counts(norm)),('character',char_counts(norm))):
                entries=[]
                for term,value in counts.items():
                    idx=self.vocabs[name].get(term,-1) if name in self.vocabs else self.disk_id(name,term)
                    stats[name+'_total']+=value
                    if idx<0:stats[name+'_oov']+=value
                    else:entries.append((idx,value))
                denom=math.sqrt(sum(value*value for _,value in entries))
                if denom:
                    b=self.schema['blocks'][name]
                    for idx,value in sorted(entries):
                        indices.append(b['offset']+idx);data.append(b['weight']*value/denom)
                    block_nnz[name]+=len(entries)
            start=0
            for name,values in zip(BLOCKS[2:],self.extractor.numeric(raw)):
                vec=np.asarray(values,dtype=np.float64)/self.divisors[start:start+len(values)]
                start+=len(values);denom=float(np.linalg.norm(vec))
                if denom:
                    b=self.schema['blocks'][name]
                    for idx in np.flatnonzero(vec):
                        indices.append(b['offset']+int(idx));data.append(b['weight']*float(vec[idx])/denom)
                        block_nnz[name]+=1
            indptr.append(len(data))
        matrix=sparse.csr_matrix((np.frombuffer(data,dtype=np.float32),np.frombuffer(indices,dtype=index_dtype),
            np.frombuffer(indptr,dtype=np.int64)),shape=(len(raw_urls),self.schema['n_features']))
        assert np.isfinite(matrix.data).all()
        return matrix,block_nnz,stats


def transform_splits(progress):
    transformer=FrozenTransformer();telemetry('transform_loaded',lookup_mode=transformer.lookup_mode)
    progress.execute('''CREATE TABLE IF NOT EXISTS batches(split TEXT,start INTEGER,stop INTEGER,nnz INTEGER,
       block_nnz TEXT,token_stats TEXT,matrix_sha256 TEXT,mapping_sha256 TEXT,PRIMARY KEY(split,start))''');progress.commit()
    for name,(filename,total) in SPLITS.items():
        directory=OUT/'batches'/name;directory.mkdir(parents=True,exist_ok=True)
        done=progress.execute('SELECT COALESCE(MAX(stop),0) FROM batches WHERE split=?',(name,)).fetchone()[0]
        for start,rows in batches(filename,done):
            mat,block_nnz,stats=transformer.transform([row['raw_url'] for row in rows])
            path=directory/f'{start:09d}.npz';tmp=directory/f'{start:09d}.partial.npz'
            sparse.save_npz(tmp,mat,compressed=True);tmp.replace(path)
            mapping=directory/f'{start:09d}.csv';tmpmap=mapping.with_suffix('.partial')
            with tmpmap.open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(['row_index','sample_id','label','raw_url_sha256'])
                for i,row in enumerate(rows,start):
                    w.writerow([i,row['sample_id'],row['label'],hashlib.sha256(row['raw_url'].encode()).hexdigest()])
            tmpmap.replace(mapping)
            progress.execute('INSERT INTO batches VALUES (?,?,?,?,?,?,?,?)',(name,start,start+len(rows),mat.nnz,
                json.dumps(block_nnz),json.dumps(stats),hashfile(path),hashfile(mapping)));progress.commit()
            telemetry('transform',split=name,rows=start+len(rows),nnz=mat.nnz)
            if (start+len(rows))%50000==0 or start+len(rows)==total:
                print(f'Transform {name}: {start+len(rows):,}/{total:,}',flush=True)
        assert progress.execute('SELECT MAX(stop) FROM batches WHERE split=?',(name,)).fetchone()[0]==total
    del transformer


def assemble(progress):
    schema=json.loads((OUT/'feature_schema.json').read_text());width=schema['n_features'];results={}
    for name,(_,nrows) in SPLITS.items():
        prior=state(progress,'assembled_'+name)
        if prior:results[name]=prior;continue
        parts=progress.execute('SELECT start,stop,nnz,block_nnz,token_stats FROM batches WHERE split=? ORDER BY start',(name,)).fetchall()
        nnz=sum(row[2] for row in parts);index_type=np.int32 if max(nnz,width)<2**31 else np.int64
        work=OUT/'assembly'/name;work.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(OUT).free<(nnz*(4+np.dtype(index_type).itemsize)+nrows*16)*1.4:
            raise RuntimeError('Insufficient storage for exact sparse assembly. All checkpoints preserved; no reduction performed.')
        # Memmaps represent sparse CSR arrays, never a dense rows-by-features matrix.
        arrays={}
        for key,dtype,shape in [('data',np.float32,(nnz,)),('indices',index_type,(nnz,)),('indptr',index_type,(nrows+1,)),('sample_ids',np.int64,(nrows,)),('labels',np.int8,(nrows,))]:
            path=work/(key+'.npy')
            arrays[key]=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=dtype,shape=shape)
        completed=state(progress,'assembly_part_'+name) or 0
        rowpos=sum(p[1]-p[0] for p in parts[:completed]);nzpos=sum(p[2] for p in parts[:completed])
        if not completed:arrays['indptr'][0]=0
        for part,(start,stop,_,_,_) in enumerate(parts[completed:],completed):
            mat=sparse.load_npz(OUT/'batches'/name/f'{start:09d}.npz')
            arrays['data'][nzpos:nzpos+mat.nnz]=mat.data;arrays['indices'][nzpos:nzpos+mat.nnz]=mat.indices
            arrays['indptr'][rowpos+1:stop+1]=mat.indptr[1:]+nzpos
            with (OUT/'batches'/name/f'{start:09d}.csv').open(encoding='utf-8',newline='') as f:
                for i,row in enumerate(csv.DictReader(f),start):
                    arrays['sample_ids'][i]=int(row['sample_id']);arrays['labels'][i]=int(row['label'])
            rowpos=stop;nzpos+=mat.nnz
            for a in arrays.values():a.flush()
            state(progress,'assembly_part_'+name,part+1);progress.commit()
        assert rowpos==nrows and nzpos==nnz
        mat=sparse.csr_matrix((arrays['data'],arrays['indices'],arrays['indptr']),shape=(nrows,width),copy=False)
        path=OUT/(name+'_features.npz');tmp=OUT/(name+'_features.partial.npz')
        sparse.save_npz(tmp,mat,compressed=True);tmp.replace(path)
        for key in ('sample_ids','labels'):shutil.copyfile(work/(key+'.npy'),OUT/(name+'_'+key+'.npy'))
        with (OUT/(name+'_rows.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['row_index','sample_id','label','raw_url_sha256'])
            for start,*_ in parts:
                with (OUT/'batches'/name/f'{start:09d}.csv').open(encoding='utf-8',newline='') as src:
                    reader=csv.reader(src);next(reader);w.writerows(reader)
        blocks={b:sum(json.loads(p[3])[b] for p in parts) for b in BLOCKS}
        tokens={k:sum(json.loads(p[4])[k] for p in parts) for k in ('word_oov','word_total','character_oov','character_total')}
        info={'shape':[nrows,width],'nnz':nnz,'dtype':str(mat.dtype),'index_dtype':str(mat.indices.dtype),
          'sparsity':1-nnz/(nrows*width),'file_bytes':path.stat().st_size,'sha256':hashfile(path),
          'block_nnz':blocks,'token_stats':tokens}
        state(progress,'assembled_'+name,info);progress.commit();results[name]=info
        telemetry('assembled',split=name,nnz=nnz,bytes=path.stat().st_size)
        print('Assembled '+name+': '+str(info['shape'])+', nnz='+str(nnz),flush=True)
        del mat,arrays
    return results


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    config=configuration();config_path=OUT/'feature_config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text(encoding='utf-8'))==config,'Configuration/code changed; retain this run.'
    else:atomic_json(config_path,config)
    telemetry('run_started')
    inputs=verify_inputs();telemetry('inputs_verified');verify_checkpoints()
    progress=sqlite3.connect(OUT/'progress.sqlite3');progress.execute('CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY,value TEXT)');progress.commit()
    if state(progress,'complete'):
        print('Feature matrices already complete; no refit or retransformation.');progress.close();return
    fit()
    if not (OUT/'fit_manifest.json').exists():
        schema=json.loads((OUT/'feature_schema.json').read_text())
        atomic_json(OUT/'fit_manifest.json',{'fit_scope':'Training only','fit_rows':480152,
          'training_csv_sha256':hashfile(SOURCE/'training.csv'),'vocab_sha256':hashfile(OUT/'vocabularies.sqlite3'),
          'scaler_sha256':hashfile(OUT/'numeric_scalers.json'),'block_sizes':{k:v['size'] for k,v in schema['blocks'].items()},
          'labels_used':False,'validation_or_calibration_or_testing_fit':False})
    transform_splits(progress);results=assemble(progress)
    code=OUT/'extractors';code.mkdir(exist_ok=True)
    for name in ('url_features.py','preparation_rules.py','feature_stage3_v3.py'):
        shutil.copyfile(ROOT/'scripts'/name,code/name)
    shutil.copyfile(PSL,code/'public_suffix_list.dat')
    standalone='''"""Frozen Stage 3 transformer. No fit method and no network calls."""
import array, functools, json, math, sqlite3
from pathlib import Path
import numpy as np
import psutil
from scipy import sparse
from url_features import URLFeatures,safe_normalize,word_counts,char_counts
OUT=Path(__file__).resolve().parents[1]
PSL=Path(__file__).resolve().parent/'public_suffix_list.dat'
BLOCKS=['word','character','structural','entropy','brand']
'''+inspect.getsource(FrozenTransformer)
    (code/'frozen_transformer.py').write_text(standalone,encoding='utf-8')
    (OUT/'requirements-lock.txt').write_text(f'numpy=={np.__version__}\nscipy=={scipy.__version__}\npsutil=={psutil.__version__}\n',encoding='utf-8')
    atomic_json(OUT/'feature_block_weights.json',{'weights':WEIGHTS,'basis':'Neutral equal weights after block-wise L2; not optimized or evaluated.','future_tuning':'Stage 4 Validation only; never Testing.'})
    schema=json.loads((OUT/'feature_schema.json').read_text())
    atomic_json(OUT/'preprocessing_manifest.json',{'fit_scope':'Training only','fit_rows':480152,
      'input_manifest_sha256':hashfile(OUT/'input_manifest.json'),'config_sha256':hashfile(config_path),
      'vocabulary_sha256':hashfile(OUT/'vocabularies.sqlite3'),'scalers_sha256':hashfile(OUT/'numeric_scalers.json'),
      'feature_names_sha256':hashfile(OUT/'feature_names.json'),'ordered_blocks':BLOCKS,
      'raw_preservation':'V3 CSV preserved; each output row links sample_id/label/raw SHA-256 to its original split row.',
      'labels_are_targets_only':True,'model_training_started':False,'calibration_started':False,
      'source_contract_override':'Current explicit user approval authorizes Stage 3; earlier V3 authorization flags are retained unchanged.'})
    atomic_json(OUT/'feature_engineering_results_v3.json',{'status':'PREPARED_PENDING_VALIDATION','splits':results,
       'block_sizes':{k:v['size'] for k,v in schema['blocks'].items()},'total_rows':sum(x['shape'][0] for x in results.values()),
       'total_features':schema['n_features'],'fit_rows':480152,'weights':WEIGHTS})
    state(progress,'complete',True);progress.commit();progress.close()


if __name__=='__main__':main()
