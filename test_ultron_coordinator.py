import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from ultron_coordinator import Coordinator,route,panel_control
from ultron_reactions import MODES,Reactions,ambient


class CoordinatorTests(unittest.TestCase):
    def test_switch_without_replacing_a_pending_job(self):
        c=Coordinator()
        from ultron_wake import luna_command
        self.assertEqual(luna_command('HALUNA TakeOver'),'take over')
        self.assertIsNone(luna_command('HALUNA open files'))
        job=c.begin('index D:/coding',True)
        self.assertEqual(job.mode,'processing')
        self.assertEqual(panel_control('Ultron, take over'),'handoff_ultron')
        self.assertEqual(panel_control('hand it back to Luna'),'handoff')
        self.assertEqual(panel_control('write another file'),None)
        for phrase,source,expected in [('Ultron, take over',True,False),
                                       ('take over',True,True),
                                       ('TakeOver',False,False),
                                       ('HALUNA TakeOver',False,True),
                                       ('hand it back to Ultron',True,False)]:
            clean,_=route(phrase,source)
            self.assertIn('same task',c.control(clean))
            self.assertIs(job,c.current)
            self.assertEqual(job.luna,expected)
        self.assertEqual(c.begin('index D:/search',False).mode,'processing')
    def test_explicit_delegation(self):
        self.assertEqual(route("Ultron, ask Luna to remind me in 20 minutes to read",False),("remind me in 20 minutes to read",True))
        self.assertEqual(route("Luna, ask Ultron to open Paint",True),("open Paint",False))
        self.assertEqual(route("Tell me about Luna",False),("Tell me about Luna",False))

    def test_progress_and_stale_completion(self):
        c=Coordinator()
        events=[]
        c.send=events.append
        c.state('listening')
        self.assertEqual(events[-1]['mode'],'listening')
        first=c.begin('write code for private-project',False)
        self.assertEqual(events[-1]['mode'],'coding')
        c.task(first,dict(steps=[dict(status='verified'),dict(status='running',title='Search',capability='web')]))
        self.assertIn('1 of 2',c.control("What is Ultron working on?"))
        self.assertEqual(events[-1]['mode'],'searching')
        self.assertNotIn('private-project',repr(events))
        second=c.begin('make a presentation',False)
        self.assertFalse(c.finish(first,'late answer'))
        self.assertEqual(events[-1]['mode'],'processing')
        c.task(second,dict(status='failed'))
        c.finish(second,'could not finish')
        self.assertEqual(events[-1]['mode'],'confused')
        c.stop()
        self.assertEqual(events[-1]['mode'],'idle')

    def test_handoff_does_not_repeat_or_cancel(self):
        from ultron import UltronCore
        from jarvis_brain import Brain
        core=UltronCore.__new__(UltronCore)
        core.brain=Mock()
        core.speaker=Mock()
        core.speaker.is_busy.return_value=False
        core.cfg=Mock()
        core.cfg.get.return_value=True
        core._history_msgs=[]
        core._msg_seq=0
        core.ui=Mock()
        core.coordinator=Coordinator()
        core.send_chat('write a Python script')
        turn=core.brain.handle_async.call_args.kwargs['turn']
        core.send_chat("Luna, what is Ultron working on?",luna=True)
        core.send_chat("Ultron, let Luna handle this")
        self.assertTrue(turn.luna)
        core.brain.handle_async.assert_called_once()
        core.brain.cancel.assert_called_once()
        core.speaker.stop.assert_called_once()
        brain=Brain.__new__(Brain)
        brain.speaker=core.speaker
        brain._cancel=threading.Event()
        brain._cancel.turn=turn
        brain._say('Ready')
        brain.speaker.say.assert_called_with('Ready',luna=True)

    def test_reminder_presenter(self):
        from ultron_tasks import PersonalData
        with tempfile.TemporaryDirectory() as tmp:
            p=PersonalData(str(Path(tmp)/'db'))
            with patch('ultron_tasks.time.time',return_value=100):
                p.remind('1 minute','test',presenter='luna')
            rows=[]
            PersonalData(p.path).fire_due(rows.append)
            self.assertEqual(rows[0]['presenter'],'luna')

    def test_animation_states(self):
        r=Reactions()
        self.assertEqual(len(r.frames),144)
        for mode in MODES:
            self.assertNotEqual(r.draw(mode,0).tobytes(),r.draw(mode,.28).tobytes())
        c=Coordinator()
        c.send=lambda event:r.receive(event,1)
        turn=c.begin('search for music',True)
        c.task(turn,dict(status='done'))
        c.finish(turn,'Done')
        self.assertEqual(r.select(1.1),'searching')
        self.assertEqual(r.select(2,True),'idle')
        self.assertEqual(r.select(3),'celebrating')
        self.assertEqual(r.select(5.5),'idle')
        self.assertEqual(ambient(SimpleNamespace(power_plugged=False,percent=14),False),'battery')
        self.assertEqual(ambient(SimpleNamespace(power_plugged=True,percent=14),True),'music')
        self.assertEqual(ambient(None,False),'idle')
