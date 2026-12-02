import unittest
from jungle_nnue.leaf_teacher_check import qualified_target


class LeafTeacherCheckTests(unittest.TestCase):
    def test_proved_loss_rejects_confident_draw_or_wrong_direction(self):
        self.assertTrue(qualified_target([.03, .52, .45], forced_loss=True))
        self.assertFalse(qualified_target([.001, .009, .99], forced_loss=True))
        self.assertFalse(qualified_target([.7, .2, .1], forced_loss=True))
        self.assertFalse(qualified_target([.1, .45, .45], forced_loss=True))
        self.assertTrue(qualified_target([.52, .03, .45], forced_win=True))
        self.assertFalse(qualified_target([.009, .001, .99], forced_win=True))


if __name__ == '__main__':
    unittest.main()
