"""007-N controller and wire protocol checks. No camera, weights or training."""
import json
import socket
import struct
import unittest

import numpy as np

from runtime.behavior import Body, fits
from runtime.transport import Link, encode


def project(point):
    return np.array([320.,180.])+np.asarray(point)*[20.,-20.],20.


class MotionTests(unittest.TestCase):
    def test_route_reaches_each_cap_then_returns(self):
        for cap,grade,peak in [(4,'good',4),(6,'good',6),(8,'good',8),(0,'good',12),(6,'fair',4)]:
            with self.subTest(cap=cap,grade=grade):
                pet = Body(cap)
                pet.key('route')
                distances = []
                for _ in range(400):
                    pet.tick(.1,grade,project)
                    distances.append(np.linalg.norm(pet.pos))
                self.assertAlmostEqual(max(distances),peak)
                self.assertAlmostEqual(distances[-1],0)
                self.assertEqual(pet.plan,'idle')

    def test_low_quality_holds_motion_stop_is_respected(self):
        pet = Body()
        pet.pos[:] = [5.,0.]
        pet.key('home')
        for grade in ('poor','lost'):
            pet.tick(.1,grade,project)
            self.assertEqual(pet.action,'alert')
            self.assertEqual(pet.pos[0],5)
        for key in ('verify','stop'):
            pet.key(key)
            pet.tick(.1,'fair',project)
            self.assertEqual(pet.pos[0],5)
        pet.key('home')
        pet.tick(.1,'fair',project)
        self.assertLess(pet.pos[0],5)

    def test_no_teleport_and_radius_control(self):
        pet = Body(6)
        pet.move(1,1)
        pet.tick(10.,'good',project)
        self.assertAlmostEqual(np.linalg.norm(pet.pos),.12*.8)
        for _ in range(100):
            pet.tick(.1,'good',project)
        self.assertAlmostEqual(np.linalg.norm(pet.pos),6.)
        for cap in (8,0,4):
            pet.key('limit')
            self.assertEqual(pet.limit,cap)
        self.assertEqual(pet.plan,'home')

    def test_convex_play_area_and_body_margin(self):
        pet = Body()
        self.assertFalse(pet.set_polygon([[0,0],[1,0],[1,1]]))
        self.assertTrue(pet.set_polygon([[-2,-2],[2,-2],[2,2],[-2,2]]))
        self.assertFalse(pet.set_polygon([[-2,-2],[2,-2],[1,0],[2,2],[-2,2]]))
        pet.move(1,0)
        for _ in range(50):
            pet.tick(.1,'good',project)
        self.assertTrue(1.4<pet.pos[0]<=1.5)
        self.assertTrue(pet.set_polygon([]))
        pet.tick(.1,'good',project)
        self.assertGreater(pet.pos[0],1.5)

    def test_no_radius_still_respects_view(self):
        pet = Body(0)
        pet.move(0,1)
        for _ in range(300):
            pet.tick(.1,'good',project)
        self.assertTrue(fits(*project(pet.pos)))
        self.assertLess(pet.pos[1],8.)
        self.assertFalse(fits([320.,10.],20.))

    def test_wander_rest_and_walk(self):
        pet = Body()
        pet.key('auto')
        states = set()
        for _ in range(1200):
            pet.tick(.1,'good',project)
            states.add(pet.action)
            self.assertLessEqual(np.linalg.norm(pet.pos),6.+1e-6)
        self.assertTrue({'walk','look','rest'}<=states)

    def test_home_after_camera_pan_can_reenter(self):
        pet = Body(8)
        pet.pos[:] = [0.,6.]
        def panned(point):
            xy,size = project(point)
            return xy-[0.,100.],size
        self.assertFalse(fits(*panned(pet.pos)))
        pet.key('home')
        for _ in range(90):
            pet.tick(.1,'good',panned)
        self.assertAlmostEqual(np.linalg.norm(pet.pos),0.)


class TransportTests(unittest.TestCase):
    def test_no_incorrect_planes(self):
        with self.assertRaises(ValueError):
            encode(dict(height=2,width=3),np.zeros((3,2,3),np.uint8))

    def test_one_in_flight_and_no_wrong_ack(self):
        link = Link(0)
        self.addCleanup(link.close)
        with socket.create_connection(('127.0.0.1',link.port),timeout=2) as sock:
            link.connect()
            frame = np.arange(18,dtype=np.uint8).reshape(2,3,3)
            meta = dict(id=1,width=3,height=2,message='home')
            self.assertTrue(link.present(meta,frame))
            self.assertFalse(link.present(meta,frame))
            with sock.makefile('rb') as reader:
                n,m = struct.unpack('<II',reader.read(8))
                self.assertEqual(json.loads(reader.read(n)),meta)
                self.assertEqual(reader.read(m),frame.tobytes())
                sock.sendall(b'{"type":"ack","id":3}\n{"type":"key","key":"stop"}\n')
                self.assertEqual(link.events.get(timeout=2)['type'],'key')
                self.assertEqual(link.mismatches,1)
                self.assertFalse(link.free.is_set())
                sock.sendall(b'{"type":"ack","id":1}\n')
                self.assertTrue(link.free.wait(2))
                self.assertEqual(link.acks,1)
