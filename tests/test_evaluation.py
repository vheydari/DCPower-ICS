import unittest,numpy as np,pandas as pd
from revision.evaluation_protocol import evaluation_masks,evaluate_events
from evaluate_baselines import point_adjust

class EvaluationTests(unittest.TestCase):
 def data(self):
  t=np.arange(200);y=np.zeros(200,int);y[10:20]=1;y[40:50]=1;y[180:200]=1
  sc=np.where(y,'X','Normal');sc[40:50]='FALSE_HEALTHY_SUBSYSTEM'
  d=pd.DataFrame(dict(timestamp=t,label=y,attack_scenario=sc))
  e=[dict(start_s=10,duration_s=10,scenario='X'),dict(start_s=40,duration_s=10,scenario='FALSE_HEALTHY_SUBSYSTEM'),dict(start_s=180,duration_s=20,scenario='X')]
  return d,e
 def test_first_normal_alarm_does_not_credit_event(self):
  np.testing.assert_array_equal(point_adjust(np.array([0,1,1,0]),np.array([0,0,0,1])),[0,0,0,1])
 def test_last_positive_and_truncated_event(self):
  np.testing.assert_array_equal(point_adjust(np.array([0,1,1]),np.array([0,0,1])),[0,1,1])
 def test_mask_overlap_and_active_events(self):
  d,e=self.data();m=evaluation_masks(d,e)
  self.assertEqual(int((~m['all_recovery_masked']).sum()),80)
  self.assertTrue(m['all_recovery_masked'][d.label.eq(1)].all())
  self.assertEqual(int((~m['primary_observable']).sum()),10)
  self.assertEqual(int((~m['primary_recovery_masked']).sum()),90)
  np.testing.assert_array_equal(m['primary_recovery_masked'],m['primary_observable']&m['all_recovery_masked'])
 def test_boundaries_and_adjacent_events(self):
  d,e=self.data();m=evaluation_masks(d,e)
  self.assertFalse(m['all_recovery_masked'][20]);self.assertTrue(m['all_recovery_masked'][110])
  d.loc[20:29,'label']=1;e.append(dict(start_s=20,duration_s=10,scenario='X'))
  m=evaluation_masks(d,e);self.assertTrue(m['all_recovery_masked'][20:30].all())
 def test_event_metrics_use_timestamps_not_concatenated_rows(self):
  d,e=self.data();p=np.zeros(len(d),bool);p[10]=True;p[50]=True
  m=evaluation_masks(d,e);r=evaluate_events(d,p,e,m['primary_observable'])
  self.assertEqual((r['tp'],r['fp'],r['windows_detected'],r['windows_total']),(1,1,1,2))
  self.assertEqual(r['pa_tp'],10)
  r=evaluate_events(d,p,e,m['primary_recovery_masked']);self.assertEqual(r['fp'],0)
