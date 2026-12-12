from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import run_m4 as runner
from tools.review_m4 import review


class ReviewTests(unittest.TestCase):
    def test_missing_variant_cannot_mark_study_complete(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'OUT',Path(tmp)):
            runner.save('search.json',[]);runner.save('recovery.json',[])
            with self.assertRaisesRegex(ValueError,'parent/variant'):
                review(Path(tmp),dict(parents=[dict(run_id='parent')],variants=['A'],branches=['AB']))
            self.assertFalse((Path(tmp)/'completion.json').exists())

    def test_excess_candidate_budget_cannot_mark_study_complete(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'OUT',Path(tmp)):
            runner.save('search.json',[dict(parent='parent',branch='AB',candidates=9,records=list(range(9)))])
            runner.save('recovery.json',[dict(parent='parent',variant='A')])
            with self.assertRaisesRegex(ValueError,'budget'):
                review(Path(tmp),dict(parents=[dict(run_id='parent')],variants=['A'],branches=['AB']))
            self.assertFalse((Path(tmp)/'completion.json').exists())


if __name__=='__main__':unittest.main()
