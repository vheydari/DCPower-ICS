import copy,json,random,unittest
from pathlib import Path
import plant_model as pm
import generate_dataset as gen

class ControlTests(unittest.TestCase):
 def state(self):
  s=pm.PowerPlantState(rng=random.Random(42))
  for _ in range(50):pm.step(s)
  return s
 def outage(self,s):s.utility_available=False;s.utility_degraded=True
 def test_grid(self):
  s=self.state()
  for _ in range(40):
   o=pm.step(s);self.assertEqual((s.pcc_breaker_cmd,s.pcc_breaker,s.gen1_cmd,s.gen2_cmd),(1,1,0,0));self.assertEqual(s.ats_timer,0)
 def test_maintenance_transfer_and_return(self):
  s=self.state();self.outage(s);trace=[]
  for k in range(1,31):
   o=pm.step(s);trace.append((k,s.ats_state,s.pcc_breaker,s.gen1_p))
   self.assertEqual(s.pcc_breaker,s.pcc_breaker_cmd)
   if k<=8:self.assertEqual(s.ats_state,'UTILITY')
   else:
    self.assertEqual(s.ats_state,'GENERATOR');self.assertEqual(s.pcc_breaker,0)
    self.assertEqual(s.gen1_breaker,1);self.assertEqual(s.gen2_breaker,1)
    self.assertGreater(s.gen1_p,35);self.assertGreater(s.gen2_p,35)
  s.utility_available=True;s.utility_degraded=False
  pm.step(s);self.assertEqual((s.ats_state,s.pcc_breaker,s.ats_timer),('UTILITY',1,0))
  for _ in range(20):pm.step(s)
  self.assertEqual((s.gen1_running,s.gen2_running,s.gen1_breaker,s.gen2_breaker),(0,0,0,0))
 def test_nonzero_start_delay_without_scenario(self):
  s=self.state();self.outage(s);s.health.gen_start_delay_s={'gen1':12.,'gen2':12.}
  for k in range(1,16):
   pm.step(s)
   self.assertEqual(s.gen1_running,int(k>=12))
   if k<12:self.assertEqual(s.gen1_p,0)
   if k==12:self.assertEqual(s.gen1_p,55.)
   if k>=13:self.assertEqual((s.ats_state,s.pcc_breaker),('GENERATOR',0))
 def test_repeated_cycles_reset(self):
  s=self.state()
  for _ in range(3):
   self.outage(s)
   for k in range(1,16):
    pm.step(s);self.assertEqual(s.pcc_breaker,int(k<=8))
   s.utility_available=True;s.utility_degraded=False
   for _ in range(30):pm.step(s)
   self.assertEqual(s.ats_timer,0);self.assertEqual(s.gen1_start_elapsed_s,0)
 def test_interrupted_transfer_no_stale_timer(self):
  s=self.state();self.outage(s)
  for _ in range(6):pm.step(s)
  s.utility_available=True;s.utility_degraded=False;pm.step(s)
  self.assertEqual(s.ats_timer,0)
  self.outage(s)
  for _ in range(8):pm.step(s);self.assertEqual(s.pcc_breaker,1)
  pm.step(s);self.assertEqual(s.pcc_breaker,0)
 def test_start_delay_resets_on_command_off(self):
  s=self.state();s.health.gen_start_delay_s={'gen1':12.,'gen2':12.};self.outage(s)
  for _ in range(6):pm.step(s)
  s.utility_available=True;s.utility_degraded=False;pm.step(s)
  self.outage(s)
  for _ in range(11):pm.step(s);self.assertEqual(s.gen1_running,0)
  pm.step(s);self.assertEqual(s.gen1_running,1)
 def test_fault_trajectories_unchanged(self):
  ref=json.loads((Path(__file__).parent/'fixtures/v1_0_0_fault_trajectories.json').read_text())
  for sc,rows in ref.items():
   s=self.state();pm.set_scenario(s,None if sc=='None' else sc)
   for expected in rows:
    o=pm.step(s);self.assertEqual({k:o[k] for k in gen.NUMERIC_FIELDS},expected,sc)
 def test_named_delay_gate_after_existing_generator_command(self):
  s=self.state();self.outage(s)
  for _ in range(30):pm.step(s)
  self.assertEqual(s.gen1_running,1)
  pm.set_scenario(s,'GEN_START_DELAY')
  for k in range(1,21):pm.step(s);self.assertEqual(s.gen1_running,int(k>=18))
 def test_specific_fault_timing(self):
  s=self.state();pm.set_scenario(s,'GEN_START_DELAY')
  for k in range(1,20):pm.step(s);self.assertEqual(s.gen1_running,int(k>=18))
  s=self.state();pm.set_scenario(s,'ATS_SLOW_TRANSFER')
  for k in range(1,31):pm.step(s);self.assertEqual(s.pcc_breaker,int(k<=28))
  s=self.state();pm.set_scenario(s,'WRONG_ATS_TIMING')
  for _ in range(30):pm.step(s);self.assertEqual(s.pcc_breaker,1)
 def test_unobservable_and_duplicate_counterfactuals(self):
  for a,b in [(None,'FALSE_HEALTHY_SUBSYSTEM'),('BREAKER_POSITION_MISMATCH','BREAKER_STATUS_SPOOF')]:
   x=self.state();y=copy.deepcopy(x);pm.set_scenario(x,a);pm.set_scenario(y,b)
   for _ in range(180):
    ox,oy=pm.step(x),pm.step(y);self.assertEqual([ox[k] for k in gen.NUMERIC_FIELDS],[oy[k] for k in gen.NUMERIC_FIELDS])
 def test_event_names_match_actions(self):
  for kind,runner in gen.RUNNERS.items():
   s=self.state();rows=[];log=[];runner(s,60,1.,0.,rows,log)
   self.assertEqual(log[0]['type'],kind)
   event=rows[:60]
   if kind in ['generator_test','brief_utility_outage']:
    self.assertTrue(all(r['utility_available']==0 for r in event));self.assertEqual(event[8]['PCC_breaker'],0)
    self.assertTrue(any(r['load_shed_stage']>0 for r in event))
   else:
    self.assertEqual(kind,'ups_bypass');self.assertTrue(all(r['UPS_bypass']==1 and r['utility_available']==1 for r in event))

if __name__=='__main__':unittest.main()
