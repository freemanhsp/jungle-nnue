"""Subset selection is a metadata budget change, not a label-based filter."""
import unittest
from jungle_nnue.data.standard_teacher_subset import select


class SubsetTests(unittest.TestCase):
    def test_keeps_all_anchors_and_only_predeclared_alternative_phases(self):
        candidates=[]
        for ply in (16,32,64,96,128):
            candidates.append({'id':f'a{ply}','kind':'anchor','position':{'ply':ply},'position_sha256':f'a{ply}'})
            for j in (0,1):
                candidates.append({'id':f'b{ply}-{j}','kind':'alternative','position':{'ply':ply+1},'position_sha256':f'b{ply}-{j}'})
        result=select({'candidates':candidates},[16,64,128])
        self.assertEqual(len(result),11)
        self.assertEqual({r['id'] for r in result if r['kind']=='anchor'},{f'a{p}' for p in (16,32,64,96,128)})
        self.assertEqual({r['position']['ply'] for r in result if r['kind']=='alternative'},{17,65,129})


if __name__=='__main__': unittest.main()
