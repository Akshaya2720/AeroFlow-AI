import unittest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)
class Tests(unittest.TestCase):
    def test_routes(self):
        for path,methods in app.openapi()['paths'].items():
            if path=="/api/feed": continue
            for method in methods:
                r = client.request(method,path,json={} if method=='post' else None)
                self.assertEqual(r.status_code,200,path)
    def test_capacity(self):
        self.assertEqual(client.post('/api/simulate',json={'gates':0}).status_code,422)
    def test_gates(self):
        for port in client.get('/api/airports').json():
            plan = client.post('/api/optimize/gates',json={'airport':port}).json()['optimized']['plan']
            last = {}
            for p in plan:
                if p['gate']:
                    self.assertGreaterEqual(p['start'],last.get(p['gate'],0))
                    last[p['gate']] = p['end']
    def test_control(self):
        r = client.post('/api/scenarios',json={}).json()
        self.assertEqual(r['baseline'],r['scenario'])
