import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("sklearn"),
                     "requires Stage 5 environment")
class Stage5CInfrastructureTests(unittest.TestCase):
    def test_feature_cache_and_svm_resume_on_tiny_arrays(self):
        from src import stage5c_experiments as job
        rng=np.random.default_rng(9)
        train=(rng.integers(0,256,(162,42,42),dtype=np.uint8),np.arange(162,dtype=np.uint8)%10)
        val=(rng.integers(0,256,(81,42,42),dtype=np.uint8),np.arange(81,dtype=np.uint8)%10)
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            with patch.object(job,"OUT",Path(directory)),patch.object(job,"arrays",side_effect=lambda s:train if s=="train" else val):
                job.features();job.features()
                job.svm()
                reports=list(Path(directory).glob("svm-C*.json"))
                self.assertEqual(len(reports),3)
                before={p.name:p.read_bytes() for p in reports}
                job.svm()
                self.assertEqual(before,{p.name:p.read_bytes() for p in reports})
                self.assertTrue(all(json.loads(p.read_text())["complete"] for p in reports))

    def test_cnn_epoch_resume_reproduces_uninterrupted_weights(self):
        import torch
        from src import stage5c_experiments as job
        rng=np.random.default_rng(123)
        train=(rng.integers(0,256,(162,42,42),dtype=np.uint8),np.arange(162,dtype=np.uint8)%10)
        val=(rng.integers(0,256,(81,42,42),dtype=np.uint8),np.arange(81,dtype=np.uint8)%10)
        original_evaluate=job.evaluate
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            full=Path(directory)/"full"; interrupted=Path(directory)/"interrupted"
            full.mkdir();interrupted.mkdir()
            with patch.object(job,"plan",return_value={"epochs":2}), patch.object(job,"arrays",side_effect=lambda s:train if s=="train" else val):
                with patch.object(job,"OUT",full):job.cnn(.001)
                calls=[0]
                def fail_second(*args):
                    calls[0]+=1
                    if calls[0]==2:raise RuntimeError("simulated interruption")
                    return original_evaluate(*args)
                with patch.object(job,"OUT",interrupted),patch.object(job,"evaluate",side_effect=fail_second):
                    with self.assertRaisesRegex(RuntimeError,"simulated"):job.cnn(.001)
                with patch.object(job,"OUT",interrupted):job.cnn(.001)
            a=torch.load(full/"cnn-lr0.001.latest.pt",weights_only=True)
            b=torch.load(interrupted/"cnn-lr0.001.latest.pt",weights_only=True)
            self.assertEqual(a["epoch"],2)
            for name,tensor in a["model"].items():self.assertTrue(torch.equal(tensor,b["model"][name]),name)
            for epoch in (1,2):
                report=json.loads((full/f"cnn-lr0.001-epoch{epoch}.json").read_text())
                self.assertTrue(np.isfinite(report["training_loss"]))
                self.assertTrue(np.isfinite(report["validation_loss"]))
                probabilities=full/f"cnn-lr0.001-epoch{epoch}.probabilities.npy"
                self.assertEqual(job.file_hash(probabilities),report["probabilities_sha256"])
                p=np.load(probabilities)
                self.assertEqual(p.shape,(81,10))
                np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
                np.testing.assert_array_equal(p,np.load(interrupted/probabilities.name))

    def test_plan_has_256_train_200_validation_without_test(self):
        from src.stage5c_experiments import plan,MANIFEST
        from src.recognition_crops import read_csv
        p=plan();rows=read_csv(MANIFEST)
        self.assertEqual(len(rows),456)
        self.assertEqual(len({r["puzzle_id"] for r in rows}),456)
        self.assertEqual(sum(r["split"]=="train" for r in rows),256)
        self.assertEqual(sum(r["split"]=="validation" for r in rows),200)
        self.assertEqual(p["batch"],128)

if __name__=="__main__":unittest.main()
