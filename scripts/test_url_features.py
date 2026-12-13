"""Local regression fixtures only; never added to data splits."""
import unittest
from pathlib import Path
from url_features import URLFeatures,safe_normalize,word_counts,char_counts,entropy,numeric_schema,edit_one

class URLFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extractor=URLFeatures(Path(__file__).resolve().parents[1]/'artifacts/data_preparation/model_b/evidence/public_suffix_list.dat')
    def fields(self,raw):
        values=self.extractor.numeric(raw)
        return {b:dict(zip(schema,values[i])) for i,(b,schema) in enumerate(numeric_schema().items())}
    def test_raw_sensitive_components(self):
        raw='HTTP://User:P%2F@EXAMPLE.COM:80/Case/%2f?a=B&b=%41#Frag'
        expected='http://User:P%2F@example.com:80/Case/%2f?a=B&b=%41#Frag'
        self.assertEqual(safe_normalize(raw),expected)
        self.assertEqual(safe_normalize(expected),expected)
    def test_missing_protocol(self):
        raw='EXAMPLE.COM/Case?Q=x#Frag'
        self.assertEqual(safe_normalize(raw),'example.com/Case?Q=x#Frag')
        d=self.fields(raw)['structural']
        self.assertEqual((d['missing_explicit_scheme'],d['scheme_http'],d['scheme_https']),(1,0,0))
    def test_protocol_relative(self):
        self.assertEqual(safe_normalize('//EXAMPLE.COM/X'),'//example.com/X')
    def test_ipv6_userinfo_port_fragment(self):
        d=self.fields('https://user:pass@[2001:db8::1]:8443/a?x=1#f')['structural']
        for name in ('ipv6_host','userinfo_present','explicit_port','nondefault_port','fragment_present'):
            self.assertEqual(d[name],1)
    def test_ipv4_and_unicode(self):
        d=self.fields('http://192.0.2.1/é')['structural']
        self.assertEqual(d['ipv4_host'],1);self.assertEqual(d['unicode_any'],1)
    def test_psl_subdomains(self):
        d=self.fields('https://a.b.example.co.uk/X')['structural']
        self.assertEqual(d['subdomain_count'],2);self.assertEqual(d['public_suffix_length'],5)
    def test_word_tf_no_idf(self):
        self.assertEqual(word_counts('abc/abc/%2F/é/A')['abc'],2)
        self.assertIn('%2F',word_counts('abc/%2F'));self.assertIn('A',word_counts('A'))
    def test_char_tf(self):
        self.assertEqual(char_counts('aaaa')['aaa'],2)
    def test_entropy(self):
        self.assertEqual(entropy('aaaa'),0);self.assertAlmostEqual(entropy('ab'),1)
    def test_brand_only_indicator(self):
        d=self.fields('https://paypal.example.com/paypal')['brand']
        self.assertEqual(d['paypal__host_outside_registered_label'],1)
        self.assertEqual(d['paypal__registered_label_exact'],0)
        self.assertTrue(edit_one('paypa1','paypal'));self.assertFalse(edit_one('paypal','paypal'))
    def test_empty_and_invalid_port(self):
        self.assertEqual(self.fields('https://example.com:99999')['structural']['raw_parser_error'],1)
        self.assertEqual(self.fields('')['structural']['url_length_chars'],0)
    def test_fixed_dimensions(self):
        for raw in ('example.com','https://xn--bcher-kva.example/','https://[2001:db8::1]/'):
            self.assertEqual([len(v) for v in self.extractor.numeric(raw)],[len(x) for x in numeric_schema().values()])

if __name__=='__main__':unittest.main()
