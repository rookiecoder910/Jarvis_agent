import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys


@unittest.skipUnless(sys.platform=="win32", "Windows desktop pet")
class PetTests(unittest.TestCase):
    def setUp(self):
        import ultron_pet as pet
        self.module = pet

    def test_drag_sleeping_pet(self):
        p = self.module
        pet = p.Pet.__new__(p.Pet)
        pet.x,pet.y,pet.last,pet.fell = 300,120,0,None
        pet.anchor = lambda: (300,120,600)
        pet.press(SimpleNamespace(x_root=350,y_root=180))
        pet.release(SimpleNamespace(x_root=350,y_root=230))
        self.assertIsNotNone(pet.fell)
        poses = p.sprites()
        for second, expected in [(0,"fall"),(.8,"dizzy"),(3,"pout"),(4.6,"return")]:
            state,t = p.reaction(second)
            self.assertEqual(state,expected)
            self.assertTrue(p.frame(poses,"idle" if state=="return" else state,t).getbbox())
        self.assertTrue(p.frame(poses,"sleep",3).getbbox())

    def test_focus_guard(self):
        with patch.object(self.module.gui,"GetForegroundWindow",return_value=12):
            with self.assertRaises(RuntimeError):
                self.module.type_text(13,"wrong window")

    def test_animation_ranges(self):
        from ultron_pet_art import pose_index
        for name,start,n,fps in [('idle',0,48,24),('sleep',48,16,8),
                                 ('dizzy',88,16,20),('pout',104,16,12)]:
            self.assertEqual([pose_index(name,i/fps) for i in range(n)],list(range(start,start+n)))
            self.assertEqual(pose_index(name,n/fps),start)
        self.assertEqual([pose_index('fall',i/24) for i in range(25)],list(range(64,88))+[87])

    def test_turn_and_hair_settle(self):
        from ultron_gaze import Gaze
        g = Gaze()
        g.track(0,0,0)
        samples = []
        for i in range(1,181):
            g.track(i/60,700,0)
            samples.append((g.head[0],g.sway))
        self.assertTrue(all(a[0]<=b[0] for a,b in zip(samples,samples[1:])))
        self.assertLess(min(s for _,s in samples),-.2)
        self.assertGreater(max(s for _,s in samples),.01)
        self.assertLess(abs(g.sway),.001)
        self.assertFalse(g.moving)

    def test_cursor_tracking(self):
        from ultron_gaze import Gaze
        g = Gaze()
        g.track(0,0,0)
        center = g.seated(0)
        g.track(.033,500,-250)
        self.assertGreater(g.eye[0],g.head[0])
        self.assertLess(g.eye[1],g.head[1])
        for i in range(2,32):
            g.track(i/30,500,-250)
        self.assertNotEqual(center.tobytes(),g.seated(0).tobytes())
        self.assertLessEqual(sum(v*v for v in g.head),1.00001)
        g.track(2,-600,0)
        self.assertLess(g.eye[0],0)
        poses=self.module.sprites()
        for state in ('sleep','fall','dizzy','pout'):
            self.assertEqual(self.module.frame(poses,state,.3,g).tobytes(),
                             self.module.frame(poses,state,.3).tobytes())

    def test_ear_flicks(self):
        from ultron_gaze import Gaze, ear_flicks
        from PIL import ImageChops
        g = Gaze()
        rest = g._head_image(False,ear_flicks(0))
        for t,side in [(1.14,0),(4.61,1)]:
            flick = ear_flicks(t)
            self.assertGreater(flick[side],.8)
            self.assertEqual(flick[1-side],0)
            delta = ImageChops.difference(rest,g._head_image(False,flick))
            left,top,right,bottom = delta.getbbox()
            self.assertLess(bottom,90)
            self.assertTrue(right<120 if side==0 else left>120)
        self.assertEqual(ear_flicks(6),(0.,0.))

    def test_lens_reflections(self):
        from ultron_gaze import Gaze, project
        from PIL import Image
        import numpy as np
        g = Gaze()
        centers = []
        for x in (-1.,0.,1.):
            g.head = (x,0.)
            im = Image.new("RGBA",(240,240))
            g._reflections(im)
            alpha = np.asarray(im)[:,:,3]
            cx,cy = project(-.426,-1.11,-.105,x,0.)
            ys,xs = np.nonzero(alpha[:,:round(cx)+19])
            self.assertTrue((((xs-cx)/17)**2+((ys-cy)/14)**2<=1.001).all())
            centers.append(np.average(xs-cx,weights=alpha[ys,xs]))
        self.assertGreater(centers[0],centers[1])
        self.assertGreater(centers[1],centers[2])

    def test_head_pat_requires_a_reversal(self):
        from ultron_gaze import HeadPat
        pat = HeadPat()
        for i,x in enumerate(range(50,105,3)):
            pat.update(i/30,x,40)
        self.assertEqual(pat.amount,0)
        for i,x in enumerate([99,90,81,72,63,56,55,55]):
            pat.update(.61+i/30,x,40)
        self.assertGreater(pat.amount,.9)
        pat.update(1.,135,110)
        self.assertEqual(pat.amount,1)
        self.assertNotEqual(*pat.flicks(1.))
        pat.update(3.,135,110)
        self.assertEqual(pat.amount,0)
        for i,x in enumerate([50,65,82,91,72,56,68]):
            pat.update(4+i/10,x,108)
        self.assertEqual(pat.amount,0)

    def test_smile_and_blush(self):
        from ultron_gaze import Gaze
        import numpy as np
        g = Gaze()
        normal = np.asarray(g.seated(0)).astype(float)
        for i,x in enumerate([60,75,90,73,61,61]):
            g.pat.update(i*.1,x,39)
        self.assertEqual(g.pat.amount,1)
        happy = np.asarray(g.seated(0)).astype(float)
        self.assertGreater(abs(happy-normal)[48:64,52:88].mean(),10)
        self.assertLess(happy[62:70,47:57,1].mean(),normal[62:70,47:57,1].mean())
