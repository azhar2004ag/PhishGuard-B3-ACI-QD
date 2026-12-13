"""Diagnostic and policy checks; fixtures never become dataset records."""
import unittest
from prepare_model_b_v2 import diagnostics,FEATURES,length_bucket

class V2RulesTests(unittest.TestCase):
    def test_missing_scheme_only_is_not_invalid(self):
        r=diagnostics('example.com/a?x=1#f','example.com','example.com',True,
                      'missing_authority_or_host|non_http_s_or_missing_scheme')
        self.assertEqual(r[-1],'')
        self.assertTrue(r[0] & (1<<FEATURES.index('missing_scheme')))
        self.assertFalse(r[0] & ((1<<FEATURES.index('http'))|(1<<FEATURES.index('https'))))
    def test_invalid_schemeless_is_not_accepted(self):
        for raw in ('example.com:99999/a','example.com:/a','example.com/%XX','example.com/ a','example.com/{a}'):
            self.assertTrue(diagnostics(raw,'example.com','example.com',True,'')[-1])
    def test_length_boundaries(self):
        self.assertEqual([length_bucket(x) for x in (99,100,149,150,199,200,299,300,499,500,999,1000)],
                         [0,1,1,2,2,3,3,4,4,5,5,6])
    def test_rare_attributes(self):
        raw='user:pass@[2001:db8::1]:8080/a%20b?q=1#x'
        result=diagnostics(raw,'2001:db8::1','',True,'')
        for key in ('ipv6','port','userinfo','at_symbol','fragment','percent_encoding','query_parameters'):
            self.assertTrue(result[0] & (1<<FEATURES.index(key)),key)
        self.assertEqual(result[-1],'')
    def test_entropy(self):
        self.assertEqual(diagnostics('aaaa','','',True,'')[3],0)
    def test_ipv4_and_unicode(self):
        flags=diagnostics('http://192.0.2.1/é','192.0.2.1','',False,'')[0]
        self.assertTrue(flags & (1<<FEATURES.index('ipv4')))
        self.assertTrue(flags & (1<<FEATURES.index('unicode')))

if __name__=='__main__':unittest.main()
