import numpy as np
import unittest
from robust_methods import *
class Tests(unittest.TestCase):
 def setUp(self): self.x=10+np.sin(np.arange(100)/4); self.rng=np.random.default_rng(42)
 def test_corrupt(self):
  for kind in ['clean','outlier','noise','missing','block']:
   y,m=corrupt(self.x,kind,.2,self.rng); self.assertEqual(y.shape,self.x.shape); np.testing.assert_equal(y[~m],self.x[~m])
 def test_imputation(self):
  y=self.x.copy(); y[20:25]=np.nan; z=latent_paths(y,1,10,self.rng); self.assertTrue(np.isfinite(z).all()); np.testing.assert_allclose(z[:,np.isfinite(y)],np.tile(y[np.isfinite(y)],(10,1))); self.assertGreater(z[:,22].std(),0)
 def test_contexts(self):
  y=self.x.copy(); y[4]=np.nan
  for name in ['raw','impute','smooth','linear']:
   z=contexts(y,1,name,5,self.rng); self.assertEqual(z.shape[1],len(y)); self.assertTrue(np.isfinite(z).any(axis=1).all())
 def test_score(self):
  y=np.arange(4.); s=np.tile(y,(5,1)); v=metrics(self.x,y,s,1); self.assertAlmostEqual(v['CRPS'],0); self.assertEqual(v['coverage80'],1)
 def test_crps(self):
  s=np.array([[0.],[2.]]); self.assertAlmostEqual(metrics(self.x,[1.],s,1)['CRPS'],.5)
if __name__=='__main__': unittest.main()
