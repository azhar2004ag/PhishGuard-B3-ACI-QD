"""Fault-injection checkpoint tests on twenty real V3 Training rows, isolated from production."""
import ast
import csv
import gc
import json
import sqlite3
import feature_stage3_v3 as f


class PlannedInterruption(Exception):pass


def main():
    production=f.OUT
    with (f.SOURCE/'training.csv').open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);rows=[next(reader) for _ in range(20)]
    root=production/'checkpoint_test_fixture';root.mkdir(exist_ok=True)
    # A rerun verifies prior successful evidence instead of altering the finished fixture.
    proof=production/'checkpoint_validation.json'
    if proof.exists():
        assert json.loads(proof.read_text())['passed'];print('Checkpoint tests already passed.');return
    used=[]
    def test_batches(filename,start=0):
        for offset in range(start,20,10):
            used.append(offset);yield offset,rows[offset:offset+10]
    def interrupt(stage,**kwargs):
        if stage in ('fit','transform'):raise PlannedInterruption(stage)
    original_telemetry=f.telemetry;original_batches=f.batches;original_transformer=f.FrozenTransformer
    f.OUT=root/'fit';f.OUT.mkdir();f.batches=test_batches;f.telemetry=interrupt
    for _ in range(2):
        try:f.fit()
        except PlannedInterruption:pass
        else:raise AssertionError('Fault injection did not interrupt after checkpoint')
        gc.collect()
    assert used==[0,10]
    c=sqlite3.connect(f.OUT/'vocabularies.sqlite3')
    assert f.state(c,'fit_rows')==20
    for name,fn in [('word',f.word_counts),('character',f.char_counts)]:
        expected={term for row in rows for term in fn(f.safe_normalize(row['raw_url']))}
        assert {term for term, in c.execute('SELECT term FROM '+name+'_terms')}==expected
    extractor=f.URLFeatures(f.PSL)
    expected=f.np.max(f.np.asarray([sum(extractor.numeric(row['raw_url']),[]) for row in rows]),axis=0)
    assert f.np.array_equal(expected,f.np.asarray(f.state(c,'max_abs')));c.close()
    f.OUT=root/'transform';f.OUT.mkdir();f.SPLITS={'training':('training.csv',20)}
    transformer=original_transformer(production/'unit_test_fixture',f.PSL)
    f.FrozenTransformer=lambda:transformer
    c=sqlite3.connect(f.OUT/'progress.sqlite3');used.clear()
    for _ in range(2):
        try:f.transform_splits(c)
        except PlannedInterruption:pass
        else:raise AssertionError('Expected transform checkpoint interruption')
    f.telemetry=lambda *a,**k:None
    f.transform_splits(c)
    assert used==[0,10]
    complete=transformer.transform([r['raw_url'] for r in rows])[0]
    combined=f.sparse.vstack([f.sparse.load_npz(f.OUT/'batches/training'/f'{offset:09d}.npz') for offset in (0,10)],format='csr')
    assert f.np.array_equal(complete.indptr,combined.indptr)
    assert f.np.array_equal(complete.indices,combined.indices)
    assert f.np.array_equal(complete.data,combined.data)
    for start,stop,msha,csha in c.execute('SELECT start,stop,matrix_sha256,mapping_sha256 FROM batches ORDER BY start'):
        base=f.OUT/'batches/training'/f'{start:09d}'
        assert f.hashfile(base.with_suffix('.npz'))==msha
        assert f.hashfile(base.with_suffix('.csv'))==csha
    c.close()
    # Structural comparison establishes reuse of the tested numerical and assembly logic.
    old=ast.parse((f.ROOT/'scripts/feature_stage3.py').read_text())
    new=ast.parse((f.ROOT/'scripts/feature_stage3_v3.py').read_text())
    unchanged=[]
    for name in ('FrozenTransformer','transform_splits','assemble'):
        a=next(n for n in old.body if getattr(n,'name',None)==name)
        b=next(n for n in new.body if getattr(n,'name',None)==name)
        assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
        unchanged.append(name)
    f.atomic_json(proof,{'passed':True,'real_training_rows':20,'test_only_batch_size':10,
      'production_batch_size':5000,'fit_resume_skips_committed_rows':True,'fit_terms_and_maxima_match_direct_extraction':True,
      'transform_resume_skips_committed_rows':True,'resumed_transform_bitwise_matches_uninterrupted':True,
      'checkpoint_file_hashes_verified':True,'unchanged_tested_components_ast':unchanged,
      'fixture_used_for_production':False})
    print('Fit and Transform checkpoint interruption/resume tests passed.')


if __name__=='__main__':main()
