from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.simulator import generate, FEATURES, TARGET
from src.study import (clean, split, top_budget, confusion, psi, rule_score,
                       fit_models, scores, calibration, cluster_bootstrap, run)

class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=generate(per_month=180)
        cls.df,cls.quality=clean(cls.raw)
        cls.parts=split(cls.df)

    def test_seed_reproducible(self):
        pd.testing.assert_frame_equal(generate(per_month=25),generate(per_month=25))

    def test_sql_reconciles_counts_and_deduplicates(self):
        q=self.quality
        self.assertEqual(q["raw"],q["exact_duplicates"]+q["excluded_invalid_or_conflicting"]+q["eligible"])
        self.assertEqual(q["eligible"],len(self.df))
        self.assertTrue(self.df.claim_id.is_unique)
        self.assertTrue((self.df.amount>0).all())
        self.assertFalse(self.df[FEATURES].isna().any().any())

    def test_conflicting_claim_rejected(self):
        row=self.df.iloc[[0]][self.raw.columns].copy()
        conflict=row.copy(); conflict["amount"]+=10
        eligible,_=clean(pd.concat([row,conflict],ignore_index=True))
        self.assertEqual(len(eligible),0)

    def test_null_and_bad_labels_rejected(self):
        row=self.df.iloc[[0]][self.raw.columns].copy()
        bad=row.copy();bad["claim_id"]="SYN-bad";bad[TARGET]=None
        got,_=clean(pd.concat([row,bad],ignore_index=True))
        self.assertEqual(len(got),1)

    def test_chronology_and_no_identity_overlap(self):
        arrays=list(self.parts.values())
        for a,b in zip(arrays,arrays[1:]):
            self.assertLess(a.submitted_at.max(),b.submitted_at.min())
            self.assertFalse(set(a.claim_id)&set(b.claim_id))
        self.assertEqual(sum(map(len,arrays)),len(self.df))
        self.assertNotIn(TARGET,FEATURES)
        self.assertNotIn("provider_id",FEATURES)
        self.assertNotIn("channel",FEATURES)

    def test_budget_exact_and_deterministic_ties(self):
        ids=["C","B","A","D"]
        mask=top_budget([2,2,2,1],ids,share=.5)
        np.testing.assert_array_equal(mask,[False,True,True,False])
        self.assertEqual(top_budget([1,2,3],["a","b","c"]).sum(),0)

    def test_confusion_counts(self):
        d=confusion([1,1,0,0],[1,0,1,0])
        self.assertEqual((d["tp"],d["fp"],d["fn"],d["tn"]),(1,1,1,1))
        self.assertAlmostEqual(d["precision"],.5)
        self.assertAlmostEqual(d["recall"],.5)
        self.assertAlmostEqual(d["false_positive_rate"],.5)

    def test_psi(self):
        ref=np.arange(100)
        self.assertAlmostEqual(psi(ref,ref),0)
        self.assertGreater(psi(ref,ref+100),.5)
        self.assertTrue(np.isfinite(psi(np.ones(10),np.ones(15))))

    def test_rule_score_shape(self):
        self.assertEqual(len(rule_score(self.df)),len(self.df))
        self.assertTrue(np.all(rule_score(self.df)>=0))

    def test_probability_score_valid(self):
        models=fit_models(self.parts["train"])
        hold=self.parts["holdout"]
        s=scores(models,hold)
        for key in ["logistic","gradient_boosting"]:
            self.assertTrue(np.all((s[key]>=0)&(s[key]<=1)))
        self.assertEqual(set(s),{"rules","isolation_forest","logistic","gradient_boosting"})

    def test_calibration_bin_counts(self):
        rows=calibration(np.array([0,1,1]),np.array([0.,.9,1.]),"holdout")
        self.assertEqual(sum(x["n"] for x in rows),3)
        self.assertEqual(rows[-1]["observed_rate"],1.)

    def test_bootstrap_equal_scores_zero_delta(self):
        hold=self.parts["holdout"]
        score=rule_score(hold)
        np.testing.assert_allclose(cluster_bootstrap(hold,score,score,replicates=20),[0,0])

    def test_end_to_end_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            report=run(Path(d))
            self.assertIn(report["selected"],["logistic","gradient_boosting"])
            self.assertEqual(report["quality"]["eligible"],14220)
            p=pd.read_csv(Path(d)/"review_policy.csv")
            self.assertTrue(p.workload.between(0,1).all())
            self.assertTrue((Path(d)/"dashboard.png").stat().st_size>1000)

if __name__=="__main__":
    unittest.main()
