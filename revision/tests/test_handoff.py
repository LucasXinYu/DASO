import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from revision.core import write,read,sha
from revision.workflow import seal,verify,source_hashes
from revision.locking import WorkLock

class HandoffTests(unittest.TestCase):
    def test_controller_lock(self):
        with tempfile.TemporaryDirectory() as d:
            with WorkLock(d):
                with self.assertRaises(RuntimeError):
                    with WorkLock(d):pass
            with WorkLock(d):pass
    def test_corrupt_retained_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.safetensors';p.write_bytes(b'weights');seal(d);verify(d)
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):verify(d)
    def test_source_provenance(self):
        self.assertIn('revision/train.py',source_hashes());self.assertIn('sft.py',source_hashes())
    def test_complete_report_and_corruption(self):
        try:import scipy
        except ImportError:self.skipTest('statistics dependency not installed')
        from revision.report import export,paired_interval,seal_report
        with tempfile.TemporaryDirectory() as d:
            work=Path(d)/'work';repo=Path(d)/'repo';repo.mkdir();work.mkdir()
            items=[]
            for cat in ('Office_Products','Industrial_and_Scientific'):
                for size in ('1.5B','3B'):
                    for name in ('g0p0a0','g0p1a1','g1p1a1'):
                        for seed in (11,22,33):items.append({'category':cat,'size':size,'variant':name,'seed':seed})
            for item in items:
                name=f"{item['category']}-{item['size']}-{item['variant']}-{item['seed']}";run=work/'runs'/name;run.mkdir(parents=True)
                (run/'model.safetensors').write_bytes(b'weights');seal(run)
                pred=work/'predictions'/(name+'.jsonl');pred.parent.mkdir(exist_ok=True);pred.write_text('{}\n')
                write(pred.with_suffix('.score.json'),{'engineering':False,'predictions_sha256':sha(pred),'n':1,'hr5':.1,'ndcg5':.1,'hr10':.2,'metric_semantics':'SID'})
            write(work/'completion.json',{'status':'implemented_public_suite_complete'})
            write(work/'identity.json',{'protocol':{'datasets':['Office_Products','Industrial_and_Scientific']}})
            seal(work)
            with patch('revision.workflow.inventory',return_value=items):export(work,repo)
            dest=next((repo/'reports').iterdir())
            self.assertTrue((dest/'scores.csv').exists())
            self.assertFalse(list(dest.rglob('*.safetensors')))
            self.assertFalse(list(dest.rglob('*.jsonl')))
            (dest/'RESULTS.md').write_text('Reviewed result notes')
            seal_report(dest)
            self.assertEqual(read(dest/'report-hashes.json')['RESULTS.md'],sha(dest/'RESULTS.md'))
            with self.assertRaises(ValueError):
                with patch('revision.workflow.inventory',return_value=items[:-1]):export(work,repo)
            result=paired_interval({11:.2,22:.3,33:.4},{11:.1,22:.1,33:.1})
            self.assertAlmostEqual(result['mean'],.2)
            self.assertLess(result['ci95'][0],result['mean'])
            with self.assertRaises(ValueError):paired_interval({11:1,22:2},{11:1,22:2})
            (work/'runs'/f"Office_Products-1.5B-g0p0a0-11"/'model.safetensors').write_bytes(b'bad')
            with self.assertRaises(ValueError):export(work,repo)

if __name__=='__main__':unittest.main()
