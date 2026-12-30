from multiprocessing.connection import Listener
import secrets
from threading import Thread
import unittest

from PIL import Image

from restorejev.resident import apply, endpoint


class ResidentTests(unittest.TestCase):
    def test_local_only(self):
        self.assertRaises(ValueError, endpoint, "0.0.0.0:4567")
        self.assertEqual(endpoint("127.0.0.1:27003"), ("127.0.0.1", 27003))

    def test_worker(self):
        key = secrets.token_bytes(32)
        with Listener(("127.0.0.1", 0), authkey=key) as server:
            def run():
                with server.accept() as connection:
                    [(src, dst)] = connection.recv()
                    with Image.open(src) as im:
                        im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(dst)
                    connection.send([True])
            worker = Thread(target=run, daemon=True)
            worker.start()
            im = Image.new("RGB", (5, 3))
            im.putpixel((0, 1), (8, 2, 3))
            out = apply(im, addr=server.address, key=key)
            self.assertEqual(out.getpixel((4, 1)), (8, 2, 3))
            worker.join(5)
            self.assertFalse(worker.is_alive())
