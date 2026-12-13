"""Small real-Training fixtures; no generated records are added to any split."""
import csv
import json
import sqlite3
import unittest
from feature_stage3_v3 import OUT,SOURCE,PSL,ROOT,FrozenTransformer,np,sparse,BLOCKS,URLFeatures
from url_features import safe_normalize,word_counts,char_counts,numeric_schema
from prepare_model_b import atomic_json

class SparseTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=OUT/'unit_test_fixture';cls.folder.mkdir(parents=True,exist_ok=True)
        with (SOURCE/'training.csv').open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);cls.raws=[next(reader)['raw_url'] for _ in range(20)]
        c=sqlite3.connect(cls.folder/'vocabularies.sqlite3')
        # Test-only tables: the production vocabularies are never opened for writing here.
        for name,fn in (('word',word_counts),('character',char_counts)):
            c.execute(f'CREATE TABLE IF NOT EXISTS {name}_vocab(id INTEGER PRIMARY KEY,term TEXT UNIQUE)')
            terms=sorted({t for raw in cls.raws for t in fn(safe_normalize(raw))})
            c.executemany(f'INSERT OR IGNORE INTO {name}_vocab VALUES (?,?)',enumerate(terms))
        c.commit()
        sizes={name:c.execute(f'SELECT COUNT(*) FROM {name}_vocab').fetchone()[0] for name in ('word','character')}
        sizes.update({name:len(d) for name,d in numeric_schema().items()});offset=0;blocks={}
        for name in BLOCKS:blocks[name]={'offset':offset,'size':sizes[name],'weight':1.0};offset+=sizes[name]
        atomic_json(cls.folder/'feature_schema.json',{'blocks':blocks,'n_features':offset})
        extractor=URLFeatures(PSL)
        maximum=np.max(np.asarray([sum(extractor.numeric(raw),[]) for raw in cls.raws]),axis=0)
        atomic_json(cls.folder/'numeric_scalers.json',{'divisors':np.where(maximum>0,maximum,1).tolist()})
        c.close();cls.transformer=FrozenTransformer(cls.folder,PSL)
    def test_shape_dtype_and_finite(self):
        x,_,_=self.transformer.transform(self.raws)
        self.assertEqual(x.shape,(20,self.transformer.schema['n_features']))
        self.assertEqual(x.dtype,np.float32);self.assertTrue(np.isfinite(x.data).all())
    def test_nonempty_blocks_unit_l2(self):
        x,_,_=self.transformer.transform(self.raws[:3])
        for b in self.transformer.schema['blocks'].values():
            part=x[:,b['offset']:b['offset']+b['size']]
            norms=np.asarray(part.multiply(part).sum(axis=1)).ravel()
            self.assertTrue(np.all((norms==0)|np.isclose(norms,1,atol=2e-6)))
    def test_batch_invariance_and_order(self):
        whole,_,_=self.transformer.transform(self.raws)
        split=sparse.vstack([self.transformer.transform(self.raws[:7])[0],self.transformer.transform(self.raws[7:])[0]],format='csr')
        self.assertEqual((whole!=split).nnz,0)
        reverse=self.transformer.transform(list(reversed(self.raws)))[0]
        self.assertEqual((whole!=reverse[::-1]).nnz,0)
    def test_known_training_no_oov(self):
        _,_,stats=self.transformer.transform(self.raws)
        self.assertEqual(stats['word_oov']+stats['character_oov'],0)
    def test_disk_lookup_matches_memory_lookup(self):
        reference=self.transformer.transform(self.raws[:3])[0]
        saved=self.transformer.vocabs
        try:
            self.transformer.vocabs={}
            disk=self.transformer.transform(self.raws[:3])[0]
            self.assertEqual((reference!=disk).nnz,0)
        finally:self.transformer.vocabs=saved
    def test_npz_round_trip_sparse(self):
        x,_,_=self.transformer.transform(self.raws[:2]);p=self.folder/'fixture.npz'
        sparse.save_npz(p,x);loaded=sparse.load_npz(p)
        self.assertEqual((x!=loaded).nnz,0);self.assertEqual(x.shape,loaded.shape)
    def test_real_ipv6_column_retained(self):
        c=sqlite3.connect(f'file:{(SOURCE/"preparation_v3.sqlite3").as_posix()}?mode=ro',uri=True)
        raw=c.execute("SELECT raw_url FROM records WHERE flags & 16<>0 LIMIT 1").fetchone()[0];c.close()
        x,_,_=self.transformer.transform([raw])
        block=self.transformer.schema['blocks']['structural']
        idx=block['offset']+list(numeric_schema()['structural']).index('ipv6_host')
        self.assertGreater(float(x[0,idx]),0)

if __name__=='__main__':unittest.main()
