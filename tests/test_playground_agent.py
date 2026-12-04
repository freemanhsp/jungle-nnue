"""Compact HTTP contracts and client write/retry boundaries; no native models."""
from email.message import Message
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jungle_nnue.engine.game import Game
from jungle_nnue.engine.rules import initial_position
from jungle_nnue.playground import Playground, handler_for
from jungle_nnue.playground_agent import Client, ClientError, compact_state, coordinate, move_text, parse_move

MODEL = 'P-H128-R10-seed1729'

class Dummy:
    def __call__(self,p): return .2
    def probabilities(self,p): return .6,.1,.3


class AgentBoardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.service = Playground(self.root,loader=lambda _:Dummy())

    def route(self,path,payload=None,host='127.0.0.1:8765'):
        cls = handler_for(self.service,self.root/'index.html')
        h = cls.__new__(cls); h.path=path; h.server=SimpleNamespace(server_port=8765)
        h.headers=Message();h.headers['Host']=host
        output=[];h.reply=lambda status,value,*_:output.append((status,value))
        if payload is None:
            h.do_GET()
        else:
            data=json.dumps(payload).encode();h.rfile=io.BytesIO(data)
            h.headers['Content-Type']='application/json';h.headers['Content-Length']=str(len(data))
            h.do_POST()
        return output[0]

    def new(self):
        code,state=self.route('/api/agent/new',{'model':MODEL,'human_side':1,'depth':2})
        self.assertEqual(code,200);return state

    def test_coordinates_roundtrip_and_strict_notation(self):
        self.assertEqual(coordinate(0),'A9');self.assertEqual(coordinate(59),'D1')
        self.assertEqual(parse_move('a3-a4'),[42,35])
        for square in range(63):
            self.assertEqual(parse_move(coordinate(square)+'-A9')[0],square)
        for invalid in ('A0-A1','H1-A1','A1-A10','42-35','A3-A4;quit'):
            with self.assertRaises(ValueError):parse_move(invalid)

    def test_agent_route_preserves_counts_legality_and_revision_without_history(self):
        state=self.new();self.assertEqual(state['revision'],0)
        self.assertIn('elephant:A3',state['pieces']['black']);self.assertIn('rat:G3',state['pieces']['black'])
        self.assertIn('lion:A9',state['pieces']['white'])
        self.assertIn('A3-A4',state['legal_moves'])
        code,moved=self.route('/api/agent/move',{'id':state['id'],'revision':0,'move':[42,35]})
        self.assertEqual(code,200);self.assertEqual(moved['ply'],1);self.assertEqual(moved['no_capture'],1)
        self.assertEqual(moved['turn'],-1);self.assertTrue(moved['needs_ai'])
        self.assertEqual(moved['human_wld'],[.1,.6,.3])
        self.assertNotIn('position',moved);self.assertNotIn('history',moved)
        code,duplicate=self.route('/api/agent/move',{'id':state['id'],'revision':0,'move':[42,35]})
        self.assertEqual(code,409)
        code,reply=self.route('/api/agent/ai',{'id':state['id'],'revision':1})
        self.assertEqual(code,200);self.assertEqual(reply['ply'],2)
        self.assertEqual(reply['search']['completed_depth'],2)
        self.assertNotIn('iterations',reply['search'])
        code,current=self.route('/api/agent/state?id='+state['id'])
        self.assertEqual(current,reply)
        code,full=self.route('/api/state?id='+state['id'])
        self.assertEqual(len(full['history']),2);self.assertEqual(full['position']['ply'],2)
        code,restored=self.route('/api/agent/undo',{'id':state['id'],'revision':2})
        self.assertEqual(code,200);self.assertEqual(restored['ply'],0)

    def test_browser_contract_and_host_boundary_remain(self):
        code,full=self.route('/api/new',{'model':MODEL,'depth':2})
        self.assertEqual(code,200);self.assertIn('position',full);self.assertIn('history',full)
        self.assertEqual(compact_state(full)['limits'],full['limits'])
        code,_=self.route('/api/agent/options',host='external.example:8765');self.assertEqual(code,403)
        code,_=self.route('/api/agent/replays?limit=100');self.assertEqual(code,400)
        code,_=self.route('/api/agent/state?id=unknown');self.assertEqual(code,400)

    def test_compact_replay_is_readonly_and_preserves_selected_counter(self):
        initial=self.service.new({'model':MODEL,'depth':2})
        game=Game(initial_position());from jungle_nnue.engine.rules import legal_moves
        for _ in range(3):game.push(legal_moves(game.position)[0])
        source={'id':'fixture','positions':[p.to_dict() for p in game.positions],
                'moves':game.to_dict()['moves'],'players':{'black':'P','white':'hand'},'result':{'winner':1,'reason':'den'}}
        with patch.object(self.service,'replay',return_value=source):
            code,view=self.route('/api/agent/replay?id=fixture&ply=2')
        self.assertEqual(code,200);self.assertEqual(view['ply'],2);self.assertEqual(view['no_capture'],2)
        self.assertIsNone(view['result']);self.assertEqual(view['final_result'],source['result'])
        self.assertEqual(self.service.state_by_id(initial['id'])['revision'],0)
        self.assertNotIn('positions',view);self.assertNotIn('moves',view)

    def test_failed_ai_after_successful_move_never_resends_human_move(self):
        client=Client();state={'id':'session','revision':1,'needs_ai':True}
        with patch.object(client,'request',side_effect=[state,ClientError({'error':'zero completed'})]) as request:
            with self.assertRaises(ClientError) as caught:
                client.action('move',{'id':'session','revision':0,'move':[42,35]},reply=True)
        self.assertEqual(request.call_count,2)
        self.assertEqual(request.call_args.args,('/api/agent/ai',{'id':'session','revision':1}))
        self.assertTrue(caught.exception.value['first_action_applied'])
        self.assertTrue(caught.exception.value['refresh_status_before_retry'])
        with patch.object(client.opener,'open',side_effect=[io.BytesIO(json.dumps(state).encode()),io.BytesIO(b'{')]):
            with self.assertRaises(ClientError) as malformed:
                client.action('move',{'id':'session','revision':0,'move':[42,35]},reply=True)
        self.assertTrue(malformed.exception.value['first_action_applied'])

    def test_export_is_file_receipt_and_local_client_destination_is_fixed(self):
        record={'log':Game(initial_position()).to_dict(),'formal_experiment':False}
        client=Client();target=self.root/'export.json'
        with patch.object(client,'request',return_value=record):
            receipt=client.export('session',target)
        self.assertEqual(json.loads(target.read_text()),record)
        self.assertNotIn('log',receipt);self.assertEqual(receipt['plies'],0)
        with patch.object(client,'request') as request:
            with self.assertRaises(ValueError):client.export('session',target)
            request.assert_not_called()
        for url in ('https://127.0.0.1:8765','http://external.example:8765','http://user:pass@localhost:8765','http://localhost:8765/path'):
            with self.assertRaises(ValueError):Client(url)

if __name__ == '__main__': unittest.main()
