"""Exercise the Luna bridge with isolated local Ultron sessions."""
import json
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ultron_luna import ABOUT,dispatch,encode


class LunaTests(unittest.TestCase):
    def test_unicode(self):
        request = dict(id=3,action='ask',text='café 🌙\nhello')
        self.assertEqual(json.loads(encode(request)),request)
        self.assertEqual(encode(request).count(b'\n'),1)

    def test_voice_and_stop(self):
        core = Mock()
        events = []
        dispatch(core,dict(id=7,action='voice'),events.append)
        core.voice_command.call_args.kwargs['reply']('heard','hello')
        dispatch(core,dict(id=8,action='stop'),events.append)
        core.stop.assert_called_once()
        self.assertEqual([e['id'] for e in events],[7,8])

    def test_local_session(self):
        from ultron import UltronCore
        from jarvis_brain import Brain
        from jarvis_config import Config
        from test_ultron_engine import PersonalData
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(str(Path(tmp)/'config.json'))
            core = UltronCore.__new__(UltronCore)
            core.ui = Mock()
            core.speaker = Mock()
            core.speaker.is_busy.return_value = False
            core._msg_seq = 0
            core._history_msgs = []
            core.brain = Brain(cfg,Mock(),personal=PersonalData(str(Path(tmp)/'data.sqlite3')))
            core.brain.speaker = core.speaker
            core.brain.llm = Mock()
            events = queue.Queue()
            for i,text in enumerate(('Who is Luna?', '12 + 15')):
                dispatch(core,dict(id=i,action='ask',text=text),events.put)
                answer = events.get(timeout=10)
                self.assertEqual(answer['id'],i)
                self.assertIn(ABOUT if not i else '27',answer['text'])
                core.speaker.say.assert_called_with(answer['text'],luna=True)
            core.brain.handle('11 + 12',on_start=lambda:None,on_token=lambda s:None,on_done=lambda s:None)
            self.assertEqual(core.speaker.say.call_args.kwargs,{})
            core.hub = None
            core.log = Mock()
            dispatch(core,dict(id=3,action='voice'),events.put)
            self.assertIn('microphone',events.get(timeout=1)['text'])
            core.cfg = cfg
            core.hub = Mock()
            core.hub.lost.is_set.return_value = False
            core.capturing_voice = threading.Event()
            with patch('ultron.stt_available',return_value=True), patch('ultron.record_utterance',return_value=b'a'), patch('ultron.transcribe',return_value='3 + 5'):
                dispatch(core,dict(id=4,action='voice'),events.put)
                self.assertEqual(events.get(timeout=3)['kind'],'heard')
                self.assertIn('8',events.get(timeout=5)['text'])

    def test_luna_wake_phrase(self):
        import ultron_wake
        self.assertEqual(ultron_wake.luna_command('Hey, Luna!'), '')
        self.assertEqual(ultron_wake.luna_command('HEY LUNA, open Calculator.'),'open Calculator.')
        for text in ('Hey Lunatic','Luna','I said hey Luna','hey Ultron',None):
            self.assertIsNone(ultron_wake.luna_command(text))

    def test_luna_mouth_meter(self):
        from ultron_gaze import Gaze
        g = Gaze()
        normal = g.seated(0)
        g.speech_level(0)
        quiet = g.seated(0)
        g.speech_level(.98)
        self.assertNotEqual(quiet.tobytes(),g.seated(0).tobytes())
        g.speech_level(None)
        self.assertEqual(normal.tobytes(),g.seated(0).tobytes())

    def test_wake_routing(self):
        from ultron import UltronCore
        for text in ('Hey Luna','Hey Luna, what time is it?', 'Ultron, what time is it?'):
            core=Mock()
            core.cfg.get.side_effect=lambda *a: {} if len(a)==1 else (0 if a[1]=='echo_guard_seconds' else True if a[0]=='voice' else 'ultron')
            core.speaker.is_busy.return_value=False
            core.speaker.heard_self.return_value=False
            core.speaker.spoke_since.return_value=False
            core.speaker.quiet_for.return_value=10
            core.hub.lost.is_set.return_value=False
            core.capturing_voice=threading.Event()
            def stop(*args,**kwargs):
                core.wake_stop.set()
            core.send_chat.side_effect=core.voice_command.side_effect=stop
            with patch('ultron.stt_available',return_value=True), patch('ultron.record_utterance',return_value=b'a'), patch('ultron.transcribe',return_value=text):
                UltronCore.start_wake(core)
                core.wake_thread.join(1)
                core.wake_stop.set()
            if text=='Hey Luna':
                core.speaker.say.assert_called_once_with("Hi! I'm listening.",luna=True)
                core.voice_command.assert_called_once_with(luna=True)
            elif text.startswith('Hey'):
                core.send_chat.assert_called_once_with('what time is it?',luna=True)
            else:
                core.send_chat.assert_called_once_with('what time is it?')
