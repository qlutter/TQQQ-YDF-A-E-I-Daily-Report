import unittest
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from daily import *

class DailyTests(unittest.TestCase):
    def test_archive_parity(self):
        parity()
    def test_calendar(self):
        self.assertEqual(day(expected_session(pd.Timestamp('2026-12-26 08:00',tz='Asia/Seoul'))),'2026-12-24')
        self.assertEqual(day(expected_session(pd.Timestamp('2026-12-29 08:00',tz='Asia/Seoul'))),'2026-12-28')
        self.assertEqual(day(session_after('2026-12-24',5)),'2027-01-04')
        self.assertEqual(day(expected_session(pd.Timestamp('2026-07-15 08:00',tz='Asia/Seoul'))),'2026-07-14')
    def test_independent_positions(self):
        s=state_new()
        dates=CAL.sessions_in_range('2026-12-24','2027-01-05')
        p=pd.DataFrame({'Open':100.,'Close':110.},index=dates)
        probs={g:{'p_up':.8 if g=='A' else .5,'p_atr_up05':.5 if g=='I' else .1} for g in GROUPS}
        issue(s,p,dates[0],probs,day(dates[0]),'TEST',.1)
        self.assertIsNotNone(s['accounts']['A']['position'])
        self.assertIsNone(s['accounts']['E']['position'])
        self.assertIsNotNone(s['accounts']['I']['position'])
        issue(s,p,dates[0],probs,day(dates[0]),'TEST',.1)
        self.assertEqual(len(s['signals']),3)
        settle(s,p,dates[5])
        self.assertEqual(len(s['trades']),2)
        self.assertIsNone(s['accounts']['A']['position'])
        self.assertAlmostEqual(s['accounts']['A']['cash'],INITIAL*1.1*(1-FEE)/(1+FEE))
        self.assertEqual(s['accounts']['E']['cash'],INITIAL)
        issue(s,p,dates[5],probs,day(dates[5]),'TEST',.1)
        self.assertEqual(s['signals'][-3]['action'],'EXIT + BUY_NEXT_OPEN')
    def test_late_signal_no_entry(self):
        s=state_new();date=pd.Timestamp('2026-12-24')
        p=pd.DataFrame({'Close':[100.]},index=[date])
        probs={g:{'p_up':.9,'p_atr_up05':.9} for g in GROUPS}
        issue(s,p,date,probs,day(date),'TEST',.1,False)
        self.assertTrue(all(s['accounts'][g]['position'] is None for g in GROUPS))
        self.assertEqual(s['signals'][0]['action'],'MISSED_ENTRY_WINDOW')
    def test_saved_original_models(self):
        f,d,g=build_data(*(load_seed(k) for k in ['TQQQ','QQQ','VIX']))
        for k,want in [('A',.686616),('E',.701965),('I',.722665)]:
            m={n:ydf.load_model(str(SEED/f'latest_ydf_{k}_{n}')) for n in ('target','target_atr')}
            p=targets_from_bins(predict_group(m,k,f.tail(1),g)).iloc[0]
            self.assertAlmostEqual(p.p_up,want,places=5)

if __name__=='__main__': unittest.main()
