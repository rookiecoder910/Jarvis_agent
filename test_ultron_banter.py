import unittest
import threading
from unittest.mock import Mock,patch
from ultron import UltronCore
from ultron_coordinator import Coordinator,panel_control
from jarvis_voice import Speaker

class BanterTests(unittest.TestCase):
    def setUp(self):
        c=self.core=UltronCore.__new__(UltronCore)
        c.coordinator=Coordinator()
        self.turn=c.coordinator.begin('write Python code',False)
        c.cfg=Mock()
        c.cfg.get.side_effect=lambda section,key,default=True: default
        c.speaker=Mock()
        c.speaker.quiet_for.return_value=10
        c._banter_index=c._next_banter=0
        c.state='thinking'
        c.msg=Mock()
        c.capturing_voice=threading.Event()

    def test_once_and_stale(self):
        c=self.core
        self.assertTrue(c._banter(self.turn))
        lines,guard=c.speaker.aside.call_args.args
        self.assertEqual([x[0] for x in lines],[True,False])
        self.assertFalse(c._banter(self.turn))
        c.coordinator.stop()
        self.assertFalse(guard())
        self.assertFalse(c._banter(self.turn,True))

    def test_controls_preserve_turn(self):
        c=self.core
        for cmd in ('banter now','banter off','turn banter on'):
            self.assertEqual(panel_control(cmd),'banter')
            c.send_chat(cmd)
            self.assertIs(c.coordinator.current,self.turn)
        c.speaker.cancel_aside.assert_called_once()
        c.speaker.stop.assert_not_called()

    def test_no_mic_or_muted_chatter(self):
        c=self.core
        c.capturing_voice.set()
        self.assertFalse(c._banter(self.turn))
        c.capturing_voice.clear()
        c.cfg.get.side_effect=None
        c.cfg.get.return_value=False
        self.assertFalse(c._banter(self.turn,True))

    def test_reply_preempts(self):
        with patch.object(Speaker,'_init_pygame',return_value=True),patch.object(threading.Thread,'start'):
            s=Speaker(self.core.cfg)
        s._safe_remove=Mock()
        s._aside=token=object()
        s._play_file=Mock(side_effect=lambda _:s.say('Task finished'))
        s._play_aside([(True,'first','one'),(False,'second','two')],token,lambda:True)
        s._play_file.assert_called_once_with('one')
        self.assertTrue(s._interrupt.is_set())
        self.assertEqual(s._pending,1)
        self.assertEqual(s._text_q.get_nowait()[1],'Task finished')
        self.assertEqual(s._safe_remove.call_count,2)
