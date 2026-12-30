import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from ultron_mobile import Bridge, serve
from ultron_coordinator import Coordinator

class MobileTests(unittest.TestCase):
    def setUp(self):
        self.core=SimpleNamespace(coordinator=Coordinator(),send_chat=Mock())
        self.bridge=Bridge(self.core,"11111111")

    def test_one_time_pair_and_http_auth(self):
        srv=serve(self.core,'11111111',0)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        def call(path,token='',**body):
            request=Request('http://127.0.0.1:%d/'%srv.server_port+path,json.dumps(body).encode(),
                            {'Content-Type':'application/json','Authorization':'Bearer '+token})
            with urlopen(request,timeout=3) as r:
                return json.load(r)
        with self.assertRaises(HTTPError):
            call('ask',text='hello')
        token=call('pair',code='11111111')['token']
        with self.assertRaises(HTTPError):
            call('pair',code='11111111')
        self.assertEqual(call('state',token)['mode'],'idle')
        self.core.send_chat.assert_not_called()

    def test_no_replay_or_interruption(self):
        key='a'*16
        self.core.send_chat.side_effect=lambda text,reply,luna:reply('done','Hello!')
        for _ in range(2):
            self.assertEqual(self.bridge.ask(key,'hello')[0],200)
        self.assertEqual(self.bridge.state(key)['job']['text'],'Hello!')
        task=self.core.coordinator.begin('write Python code',False)
        self.assertEqual(self.bridge.ask('b'*16,'new task')[0],409)
        self.assertIs(self.core.coordinator.current,task)
        self.assertEqual(self.bridge.state('')['mode'],'coding')
        self.core.send_chat.assert_called_once()
        self.assertEqual(self.bridge.ask('c'*16,'let Luna take over')[0],200)

    def test_pairing_limit(self):
        for i in range(6):
            self.assertIsNone(self.bridge.pair('wrong'))
        self.assertIsNone(self.bridge.pair('11111111'))
