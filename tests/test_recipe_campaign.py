"""Automatic campaign respects manual pauses, actual rest and session allocation."""
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('recipe_campaign',ROOT/'tools/run_recipe_campaign.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class RecipeCampaign(unittest.TestCase):
    def fixture(self,path,status='paused_session_boundary',sessions=1):
        policy=path/'policy.json';policy.write_text(json.dumps(dict(study_id='fixture',session_hours=8,total_wall_hours=48)))
        root=path/'artifacts/baselines/fixture';(root/'execution').mkdir(parents=True)
        (root/'execution/live_status.json').write_text(json.dumps(dict(status=status)))
        (root/'execution/ledger.json').write_text(json.dumps(dict(sessions=[dict(ended_at=datetime.now(timezone.utc).isoformat()) for _ in range(sessions)])))
        return policy,root
    def test_manual_pause_never_launches_a_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);policy,root=self.fixture(path);(root/'execution/PAUSE').touch()
            with patch.object(m,'ROOT',path),patch.object(sys,'argv',['campaign','--policy',str(policy)]),patch.object(m.subprocess,'Popen',side_effect=AssertionError('fit while paused')):m.main()
            self.assertEqual(json.loads((root/'execution/campaign_status.json').read_text())['status'],'paused_by_request')
    def test_rest_is_recorded_and_manual_pause_during_rest_stops_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);policy,root=self.fixture(path)
            def rest(seconds):
                self.assertGreater(seconds,0);self.assertLessEqual(seconds,30);(root/'execution/PAUSE').touch()
            with patch.object(m,'ROOT',path),patch.object(sys,'argv',['campaign','--policy',str(policy)]),patch.object(m.time,'sleep',side_effect=rest),patch.object(m.subprocess,'Popen',side_effect=AssertionError('no rest')):m.main()
            status=json.loads((root/'execution/campaign_status.json').read_text());self.assertEqual(status['rest_hours'],1);self.assertIn('resume_at',status)
    def test_allocation_exhausted_never_launches_another_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);policy,root=self.fixture(path,sessions=6)
            with patch.object(m,'ROOT',path),patch.object(sys,'argv',['campaign','--policy',str(policy)]),patch.object(m.subprocess,'Popen',side_effect=AssertionError('over allocation')):m.main()
            self.assertEqual(json.loads((root/'execution/campaign_status.json').read_text())['status'],'session_allocation_exhausted')


if __name__=='__main__':unittest.main()
