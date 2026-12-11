from unittest import TestCase
from src.solution_explanation import explain
from src.profile_sudoku import count_solutions

class ExplanationTests(TestCase):
    def test_trace_replays_and_exclusions_are_real(self):
        value='530070000600195000098000060800060003400803001700020006060000280000419005000080079'
        count,answer,_=count_solutions(value);self.assertEqual(count,1)
        board=list(map(int,value));steps=explain(board,list(map(int,answer)))
        self.assertEqual(len(steps),value.count('0'))
        for step in steps:
            self.assertEqual(board,step['board_before']);i=step['index'];self.assertEqual(board[i],0)
            self.assertIn(step['value'],step['candidates'])
            for d,indices in step['excluded_by_cells'].items():
                self.assertTrue(indices)
                for j in indices:self.assertEqual(board[j],int(d))
            if step['method']=='Naked Single':self.assertEqual(len(step['candidates']),1)
            self.assertIn(step['method'],('Naked Single','Hidden Single','MRV search'))
            board[i]=step['value']
        self.assertEqual(board,list(map(int,answer)))
