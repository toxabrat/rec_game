"""Run with python -m unittest experiments.vision.test_vision on a machine with NumPy."""
import hashlib
import json
import unittest
import numpy as np
from .rank import HERE, Ranker, NAMES
from .evaluate import load, cases, run
from .transfer import evaluate


class StudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Ranker()
        cls.demo,cls.pools,cls.test = load(cls.model)

    def test_examples_are_disjoint_and_unambiguous(self):
        inputs = set()
        for group,buckets in self.demo.items():
            for goal,variant,pos,neg in cases(buckets):
                inputs.add((group,goal,variant))
                self.assertEqual(len(set(pos+neg)),4)
                self.assertFalse(set(self.test)&set(pos+neg))
                positives = set().union(*(buckets[k] for k in goal))
                self.assertTrue(set(pos)<=positives)
                self.assertFalse(set(neg)&positives)
        self.assertEqual(len(inputs),150)
        self.assertEqual(sum(len(x) for x in self.pools.values()),323)
        self.assertEqual(len(self.test),323)

    def test_reordering_feedback_and_pool_isolation(self):
        # The candidate pool is supplied separately. Labels are only used by the evaluator.
        for group,buckets in self.demo.items():
            _,_,pos,neg = next(cases(buckets))
            pool = self.pools[group]
            for key in NAMES:
                a = self.model.top(key,pool,pos,neg)
                b = self.model.top(key,pool,pos[::-1],neg[::-1])
                self.assertEqual(len(set(a)),5)
                self.assertTrue(set(a)<=set(pool))
                if key!='turns': np.testing.assert_array_equal(a,b)

    def test_empty_and_skip_only(self):
        for key in NAMES:
            pool = np.arange(10)
            self.assertEqual(len(self.model.top(key,pool[:0])),0)
            np.testing.assert_array_equal(self.model.top(key,pool),pool[:5])
            self.assertTrue(set(self.model.top(key,pool,[],[10]))<=set(pool))
            self.assertTrue(set(self.model.top(key,pool,[10],[]))<=set(pool))

    def test_browser_cache(self):
        web = HERE.parents[1]/'web'
        data = (web/'vision-data.js').read_text(encoding='utf-8')
        export = json.loads(data.split(' = ',1)[1].rstrip(';\n'))
        for group,b in export['matrices'].items():
            ids = b['ids']
            self.assertEqual(ids,[i for i,r in enumerate(self.model.rows) if r['group']==group])
            for k in ('e5','clip'):
                np.testing.assert_array_equal(self.model.K[k][np.ix_(ids,ids)],b[k])
        for r in self.model.rows:
            contents = (web/'vision-covers'/f"{r['id']}.jpg").read_bytes()
            self.assertEqual(hashlib.sha256(contents).hexdigest(),r['sha256'])

    def test_reproduce_yandex(self):
        result,*_ = run()
        saved = json.loads((HERE/'results.json').read_text(encoding='utf-8'))
        for entry in (saved,result):
            entry.pop('runtime')
            for table in ('stats','whole'):
                for row in entry[table].values():
                    row.pop('ms')
        self.assertEqual(json.loads(json.dumps(result)),saved)

    def test_reproduce_original(self):
        orig = json.loads((HERE/'original.json').read_text(encoding='utf-8'))
        for name,val in evaluate().items():
            self.assertEqual(val['precision'],orig[name]['precision'])
            for p,row in val['profiles'].items():
                self.assertEqual(row['top'],orig[name]['profiles'][p]['top'])


if __name__=='__main__':
    unittest.main()
