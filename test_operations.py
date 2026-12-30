import unittest
from unittest.mock import patch
import httpx
from test_app import client
from operations import cache
class Operations(unittest.TestCase):
    def test_gate_intervals(self):
        for p in ['BOM','DEL','COK','BLR','HYD']:
            response=client.post('/api/schedule',json={'airport':p,'closed':2})
            self.assertEqual(response.status_code,200)
            last={}
            for row in sorted(response.json()['plan'],key=lambda r:r['start']):
                g=row['gate']
                self.assertNotEqual(g,2)
                if g:
                    if row['plane']%4==0:
                        self.assertTrue(g%2)
                    self.assertGreaterEqual(row['start'],last.get(g,0))
                    last[g]=row['end']
    def test_feed_failure(self):
        cache.clear()
        with patch('operations.httpx.get',side_effect=httpx.ConnectError('offline')):
            r=client.post('/api/feed',json={}).json()
            self.assertTrue(all(v['status']=='unavailable' for v in r.values()))
    def test_consistency(self):
        r=client.get('/api/research').json()
        self.assertTrue(r['matches_data'])
        self.assertEqual(len(r['day99_risk']),40)
        for p in r['passengers'].values():
            self.assertEqual(len(p),5)
            for f in p.values():
                self.assertLessEqual(f['low'],f['high'])
    def test_twin(self):
        self.assertEqual(client.post('/api/twin',json={'closed':1,'gates':1}).status_code,422)
        self.assertEqual(client.post('/api/twin',json={}).json(),client.post('/api/twin',json={}).json())
