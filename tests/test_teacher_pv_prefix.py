import unittest
from jungle_nnue.data.teacher_pv_prefix import complete_prefix
from jungle_nnue.engine.rules import Position


class TeacherPrefixTests(unittest.TestCase):
    def position(self):
        board=[0]*63;board[0]=2;board[1]=-8;board[7]=4;board[62]=-2
        return Position(tuple(board),1,20,0).to_dict()

    def test_upstream_immobile_selection_prefix_has_only_surrender_completion(self):
        self.assertEqual(complete_prefix(self.position(),-1,[0]),([0,-1],True))

    def test_movable_selection_and_wrong_owner_are_not_rewritten(self):
        self.assertEqual(complete_prefix(self.position(),-1,[7]),([7],False))
        self.assertEqual(complete_prefix(self.position(),-1,[1]),([1],False))

    def test_actual_illegal_destination_is_rejected(self):
        with self.assertRaises(ValueError):complete_prefix(self.position(),-1,[0,1])

if __name__=='__main__':unittest.main()
