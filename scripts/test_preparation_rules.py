"""Policy regression tests; fixture strings are never added to project datasets."""
import unittest
from pathlib import Path
from preparation_rules import PublicSuffixList,url_keys,split_for

class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.psl=PublicSuffixList(Path(__file__).resolve().parents[1]/'artifacts/data_preparation/model_b/evidence/public_suffix_list.dat')
    def test_psl_multilabel(self):
        self.assertEqual(self.psl.registered('a.b.example.co.uk')[0],'example.co.uk')
    def test_psl_wildcard_exception(self):
        self.assertEqual(self.psl.registered('a.b.ck')[0],'a.b.ck')
        self.assertEqual(self.psl.registered('a.www.ck')[0],'www.ck')
    def test_psl_private(self):
        self.assertEqual(self.psl.registered('a.tenant.blogspot.com')[0],'tenant.blogspot.com')
        self.assertEqual(self.psl.registered('a.tenant.blogspot.com',False)[0],'blogspot.com')
    def test_unknown_suffix(self):
        self.assertFalse(self.psl.registered('site.invalid')[1])
    def test_no_scheme_invention(self):
        raw='example.com/path'
        k=url_keys(raw,self.psl)
        self.assertEqual(k[0],'MISSING_OR_UNSUPPORTED_SCHEME')
        self.assertNotEqual(k[5],url_keys('https://'+raw,self.psl)[5])
        self.assertNotEqual(k[5],url_keys('http://'+raw,self.psl)[5])
    def test_safe_equivalence(self):
        self.assertEqual(url_keys('HTTP://EXAMPLE.COM:80',self.psl)[5],url_keys('http://example.com/',self.psl)[5])
    def test_do_not_merge_semantically_distinct(self):
        for a,b in [('http://example.com','https://example.com'),
                    ('https://example.com/A','https://example.com/a'),
                    ('https://example.com/?a=1&b=2','https://example.com/?b=2&a=1'),
                    ('https://example.com/#a','https://example.com/#b'),
                    ('https://example.com/','https://example.com/?'),
                    ('https://example.com/%2F','https://example.com//')]:
            self.assertNotEqual(url_keys(a,self.psl)[5],url_keys(b,self.psl)[5])
    def test_ipv6_group(self):
        self.assertEqual(url_keys('https://[2001:db8::1]/',self.psl)[4],'ip6:2001:db8::1')
    def test_domain_split_not_label_or_source(self):
        a=url_keys('http://a.example.co.uk/x',self.psl)[4]
        b=url_keys('https://b.example.co.uk/y',self.psl)[4]
        self.assertEqual(a,b);self.assertEqual(split_for(a),split_for(b))
    def test_lossy_idna_quarantined(self):
        self.assertEqual(url_keys('https://faß.de/',self.psl)[-1],'LOSSY_IDNA_MAPPING')
    def test_invalid_port_unresolved(self):
        self.assertEqual(url_keys('https://example.com:99999/',self.psl)[-1],'UNRESOLVED')

if __name__=='__main__':unittest.main()
