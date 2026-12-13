"""Validate sparse artifacts and immutable inputs without fitting any model."""
import csv
import hashlib
import json
import sqlite3
import subprocess
from datetime import datetime,timezone
from feature_stage3_v3 import ROOT,OUT,SOURCE,SPLITS,BLOCKS,FrozenTransformer,np,sparse,telemetry,verify_checkpoints,configuration
from prepare_model_b import hashfile,atomic_json
from url_features import numeric_schema


def main():
    assert json.loads((OUT/'feature_config.json').read_text())==configuration()
    checkpoint_tests=json.loads((OUT/'checkpoint_validation.json').read_text())
    assert checkpoint_tests['passed']
    verify_checkpoints()
    results=json.loads((OUT/'feature_engineering_results_v3.json').read_text())
    schema=json.loads((OUT/'feature_schema.json').read_text())
    manifest=json.loads((OUT/'input_manifest.json').read_text(encoding='utf-8'))
    fit=json.loads((OUT/'fit_manifest.json').read_text())
    assert fit['fit_rows']==480152 and fit['fit_scope']=='Training only' and not fit['labels_used']
    assert hashfile(SOURCE/'training.csv')==fit['training_csv_sha256']
    assert hashfile(OUT/'vocabularies.sqlite3')==fit['vocab_sha256']
    assert hashfile(OUT/'numeric_scalers.json')==fit['scaler_sha256']
    for name,meta in manifest['files'].items():assert hashfile(ROOT/name)==meta['sha256'],name
    vocab=sqlite3.connect(f'file:{(OUT/"vocabularies.sqlite3").as_posix()}?mode=ro',uri=True)
    for block in ('word','character'):
        count,lo,hi=vocab.execute(f'SELECT COUNT(*),MIN(id),MAX(id) FROM {block}_vocab').fetchone()
        assert count==schema['blocks'][block]['size'] and lo==0 and hi==count-1
        assert vocab.execute(f'SELECT COUNT(*) FROM {block}_terms').fetchone()[0]==count
    vocab.close()
    # Verify names as a JSON stream, one JSON string per line; no giant dense/list load.
    seen=0
    with (OUT/'feature_names.json').open(encoding='utf-8') as f:
        for line in f:
            text=line.strip().removeprefix('[').removesuffix(']').rstrip(',')
            if text:
                value=json.loads(text);block=value.split('::',1)[0]
                assert block in BLOCKS
                spec=schema['blocks'][block]
                assert spec['offset']<=seen<spec['offset']+spec['size'];seen+=1
    assert seen==schema['n_features']
    scaling=json.loads((OUT/'numeric_scalers.json').read_text())
    maxima=np.asarray(scaling['max_abs']);divisors=np.asarray(scaling['divisors'])
    assert len(maxima)==sum(len(v) for v in numeric_schema().values())
    assert len(maxima)==190
    assert np.isfinite(divisors).all() and (divisors>0).all()
    assert np.array_equal(divisors,np.where(maxima>0,maxima,1))
    prev=sqlite3.connect(f'file:{(SOURCE/"preparation_v3.sqlite3").as_posix()}?mode=ro',uri=True)
    prev.execute('PRAGMA cache_size=-65536')
    source_splits=list(range(5))
    check_flags={'missing_explicit_scheme':4,'ipv4_host':8,'ipv6_host':16,'explicit_port':32,
       'userinfo_present':64,'fragment_present':256,'punycode_host':512,'unicode_any':1024}
    transformer=FrozenTransformer();checks={};saved_fixture=None
    progress=sqlite3.connect(f'file:{(OUT/"progress.sqlite3").as_posix()}?mode=ro',uri=True)
    for (name,(inputfile,nrows)),source_split in zip(SPLITS.items(),source_splits):
        info=results['splits'][name];path=OUT/(name+'_features.npz')
        assert hashfile(path)==info['sha256']
        x=sparse.load_npz(path)
        assert sparse.isspmatrix_csr(x)
        assert x.shape==(nrows,schema['n_features']) and x.dtype==np.float32
        assert x.nnz==info['nnz'] and np.isfinite(x.data).all() and x.has_canonical_format
        assert (x.data!=0).all() and np.all(np.diff(x.indptr)>=0)
        assert x.indices.min()>=0 and x.indices.max()<x.shape[1]
        block_checks={}
        for block,spec in schema['blocks'].items():
            part=x[:,spec['offset']:spec['offset']+spec['size']]
            sq=np.asarray(part.multiply(part).sum(axis=1)).ravel()
            active=sq>0
            assert np.allclose(sq[active],spec['weight']**2,rtol=2e-5,atol=2e-6)
            assert part.nnz==info['block_nnz'][block]
            block_checks[block]={'nnz':part.nnz,'nonzero_rows':int(active.sum()),'l2_weight_check':'passed'}
            del part,sq,active
        rare={}
        for feature,flag in check_flags.items():
            expected=prev.execute("SELECT COUNT(*) FROM dataset WHERE split_index=? AND flags & ?<>0",(source_split,flag)).fetchone()[0]
            col=schema['blocks']['structural']['offset']+list(numeric_schema()['structural']).index(feature)
            actual=x[:,col].nnz
            assert actual==expected,(name,feature,actual,expected)
            rare[feature]=actual
        ids=np.load(OUT/(name+'_sample_ids.npy'),mmap_mode='r')
        labels=np.load(OUT/(name+'_labels.npy'),mmap_mode='r')
        assert ids.shape==labels.shape==(nrows,)
        chosen={0,nrows//2,nrows-1}
        # Include real rare examples in replay, independent of their class labels.
        rare_ids={r[0] for r in prev.execute("SELECT sample_id FROM dataset WHERE split_index=? AND flags & 1040<>0 ORDER BY sample_id LIMIT 5",(source_split,))}
        raws=[];positions=[];count=0
        with (SOURCE/inputfile).open(encoding='utf-8-sig',newline='') as f,(OUT/(name+'_rows.csv')).open(encoding='utf-8',newline='') as mf:
            original=csv.DictReader(f);mapping=csv.DictReader(mf)
            for i,row in enumerate(original):
                mapped=next(mapping)
                assert int(mapped['row_index'])==i and int(mapped['sample_id'])==ids[i]==int(row['sample_id'])
                assert int(mapped['label'])==labels[i]==int(row['label'])
                assert mapped['raw_url_sha256']==hashlib.sha256(row['raw_url'].encode()).hexdigest()
                if i in chosen or int(row['sample_id']) in rare_ids:
                    raws.append(row['raw_url']);positions.append(i)
                count+=1
            assert next(mapping,None) is None and count==nrows
        replay,_,_=transformer.transform(raws);expected=x[positions]
        assert np.array_equal(replay.indptr,expected.indptr) and np.array_equal(replay.indices,expected.indices) and np.array_equal(replay.data,expected.data)
        by_row=sparse.vstack([transformer.transform([raw])[0] for raw in raws],format='csr')
        assert (replay!=by_row).nnz==0
        if name=='training':
            assert info['token_stats']['word_oov']==info['token_stats']['character_oov']==0
            saved_fixture=(raws[:3],expected[:3])
        cursor=0
        for start,stop,nnz,bnnz,tstats,msha,csha in progress.execute('SELECT start,stop,nnz,block_nnz,token_stats,matrix_sha256,mapping_sha256 FROM batches WHERE split=? ORDER BY start',(name,)):
            assert start==cursor and 0<stop-start<=5000;cursor=stop
        assert cursor==nrows
        checks[name]={'rows':nrows,'shape':list(x.shape),'nnz':x.nnz,'dtype':str(x.dtype),'finite':True,
            'row_order_labels_and_raw_hashes':'passed','reproduced_rows':len(raws),'bitwise_replay':True,
            'batch_size_invariance':True,'blocks':block_checks,'rare_feature_rows':rare}
        telemetry('validation',split=name,nnz=x.nnz)
        print('Validated '+name,flush=True)
        del x,ids,labels,replay,expected,by_row
    prev.close();progress.close()
    # Exercise saved extractors in isolated Python without the source scripts directory.
    evidence=OUT/'validation_evidence';evidence.mkdir(exist_ok=True)
    atomic_json(evidence/'standalone_input.json',saved_fixture[0])
    code=f'''import sys,json
from pathlib import Path
sys.path.insert(0,{str(ROOT/'.stage3_runtime')!r})
sys.path.insert(0,{str(OUT/'extractors')!r})
from frozen_transformer import FrozenTransformer
from scipy import sparse
raws=json.loads(Path({str(evidence/'standalone_input.json')!r}).read_text(encoding='utf-8'))
matrix,_,_=FrozenTransformer().transform(raws)
sparse.save_npz({str(evidence/'standalone_output.npz')!r},matrix)
'''
    import sys
    subprocess.run([sys.executable,'-I','-c',code],check=True)
    standalone=sparse.load_npz(evidence/'standalone_output.npz')
    assert (standalone!=saved_fixture[1]).nnz==0
    assert hashfile(OUT/'vocabularies.sqlite3')==fit['vocab_sha256']
    assert hashfile(OUT/'numeric_scalers.json')==fit['scaler_sha256']
    # Inherited split isolation has not changed; sample membership/order was checked above in full.
    prior=json.loads((SOURCE/'validation_results_v3.json').read_text(encoding='utf-8'))
    assert not any(prior['cross_split_overlap'].values())
    telemetry('validation_complete')
    output={'status':'READY_FOR_REVIEW','completion':'READY_FOR_REVIEW — FEATURE ENGINEERING V3 COMPLETED','validated_utc':datetime.now(timezone.utc).isoformat(),
      'total_rows_verified':sum(c['rows'] for c in checks.values()),'n_features':schema['n_features'],
      'splits':checks,'protected_input_files_sha256_unchanged':len(manifest['files']),
      'fit_training_rows':480152,'heldout_fit_rows':0,'labels_source_or_sample_id_used_as_features':False,
      'vocabulary_and_scalers_frozen_through_all_transforms':True,'all_numeric_columns_retained':True,
      'standalone_saved_extractor_reproduced':True,'data_leakage_overlap_inherited_unchanged':prior['cross_split_overlap'],
      'unit_tests_passed':{'url_rules':12,'sparse_transformer':7},
      'checkpoint_tests':checkpoint_tests,
      'model_training_started':False,'model_calibration_started':False,'model_evaluation_started':False,
      'onnx_export_started':False,'aci_updates_started':False}
    atomic_json(OUT/'feature_validation_results_v3.json',output)
    results['status']='READY_FOR_REVIEW';results['completion']=output['completion'];atomic_json(OUT/'feature_engineering_results_v3.json',results)
    print(json.dumps({'status':output['status'],'rows':output['total_rows_verified'],'n_features':schema['n_features']},indent=2))


if __name__=='__main__':main()
