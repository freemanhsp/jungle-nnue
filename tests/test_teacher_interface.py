"""Transport/history, PV legality and perspective risks without building or GPU."""
import copy
import unittest
from jungle_nnue.engine.context import common_globals
from jungle_nnue.engine.rules import Move, Position, play
from jungle_nnue.engine.teacher import audit_pv, audit_response, checked_request


class TeacherTests(unittest.TestCase):
    def test_strict_complete_state_and_history_input(self):
        board=[0]*63; board[8]=1; board[9]=-8; board[62]=-2
        p=Position(tuple(board),ply=17,no_capture=12)
        req={'id':'capture','initial':p.to_dict(),'moves':[[8,9]],'visits':8}
        game=checked_request(req)
        self.assertEqual((game.position.side,game.position.ply,game.position.no_capture),(-1,18,0))
        for bad in ({**req,'visits':True},{**req,'moves':[[8,10]]},
                    {**req,'initial':{k:v for k,v in p.to_dict().items() if k!='no_capture'}}):
            with self.assertRaises((ValueError,KeyError)): checked_request(bad)

    def test_audit_detects_lost_counter_stage_and_piece_plane(self):
        board=[0]*63; board[8]=1; board[9]=-8; board[62]=-2
        p=Position(tuple(board),ply=17,no_capture=12); end=play(p,Move(8,9))
        req={'id':'capture','initial':p.to_dict(),'moves':[[8,9]],'visits':8}
        first={'board':board,'side':1,'ply':17,'no_capture':12,'stage':1,'selected_source':8}
        state={'board':list(end.board),'side':-1,'ply':18,'no_capture':0,'stage':0,'selected_source':-1}
        spatial=[0.]*(48*81)
        for y in range(9): spatial[y*9:y*9+7]=[1.]*7
        spatial[9*81+11]=1 # opponent rat at absolute (2,1), channel9
        spatial[2*81+78]=1 # own cat at absolute (6,8), channel2
        response={'id':'capture','state':state,'replay':[{'selected':first,'completed':state}],
                  'history_halfmoves':2,'moves':[[62,55],[62,61]],'winner':None,
                  'common_globals':common_globals(end),'global64':[0.]*64,'spatial48x9x9':spatial}
        self.assertEqual(audit_response(req,response)['replayed_turns'],1)
        for field,value in [('no_capture',13),('stage',1)]:
            bad=copy.deepcopy(response);bad['replay'][0]['completed'][field]=value
            with self.assertRaises(ValueError):audit_response(req,bad)
        bad=copy.deepcopy(response);bad['spatial48x9x9'][9*81+11]=0
        with self.assertRaises(ValueError):audit_response(req,bad)

    def test_halfmove_pv_legality_and_terminal_boundary(self):
        board=[0]*63;board[10]=1;board[6]=-7
        p=Position(tuple(board),ply=399,no_capture=199)
        self.assertEqual(audit_pv(p,-1,[10,3]),2)
        self.assertEqual(audit_pv(p,10,[3]),1)
        self.assertEqual(audit_pv(p,-1,[10,-1]),2)
        self.assertEqual(audit_pv(p,10,[-1]),1)
        with self.assertRaises(ValueError):audit_pv(p,-1,[10,-1,6])
        for pv in ([10,3,6],[10,12],[6]):
            with self.assertRaises(ValueError):audit_pv(p,-1,pv)


if __name__=='__main__':unittest.main()
