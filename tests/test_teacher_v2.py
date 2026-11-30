"""New risks: root vs complete action and stage-specific surrender binding."""
import copy
import unittest
from unittest.mock import patch
from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position
from jungle_nnue.engine.teacher_v2 import audit


class TeacherV2Tests(unittest.TestCase):
    def fixture(self):
        p=initial_position(); req={'id':'a','mode':'root','initial':p.to_dict(),'moves':[],'visits':64}
        row={'stage':0,'chosen_square':42,'values':{'visits':64,'white_wld':[.2,.3,.5]},'analysis':[]}
        res={'schema':'jungle-teacher-v2','status':'ok','mode':'root','winner':None,
             'chosen_move':None,'chosen_state':None,'action':{'kind':'source','square':42},
             'neural_system':{'white_wld':[.2,.3,.5],'side_wld':[.3,.2,.5]},'search_stages':[row]}
        return p,req,res

    def test_root_cannot_fabricate_full_move_or_index_negative_square(self):
        p,req,res=self.fixture()
        with patch('jungle_nnue.engine.teacher_v2.audit_response',return_value={'pv_halfmoves_audited':0}):
            audit(req,res)
            for bad in (dict(res,chosen_move=[42,35]),dict(res,action={'kind':'source','square':-1})):
                with self.assertRaises(ValueError): audit(req,bad)
            bad=copy.deepcopy(res); bad['search_stages'][0]['chosen_square']=63
            bad['action']['square']=63
            with self.assertRaises(ValueError): audit(req,bad)

    def test_surrender_requires_exact_stage_and_selected_source(self):
        p,req,res=self.fixture(); req['mode']='recommend'; res['mode']='recommend'
        res['action']={'kind':'surrender','stage':1,'source':42}
        res['search_stages'].append({'stage':1,'chosen_square':-1,
                                    'values':{'visits':64,'white_wld':[.2,.3,.5]},'analysis':[]})
        with patch('jungle_nnue.engine.teacher_v2.audit_response',return_value={'pv_halfmoves_audited':0}):
            audit(req,res)
            bad=copy.deepcopy(res); bad['action']['source']=44
            with self.assertRaises(ValueError): audit(req,bad)
            bad=copy.deepcopy(res); bad['chosen_state']=p.to_dict()
            with self.assertRaises(ValueError): audit(req,bad)

if __name__=='__main__': unittest.main()
