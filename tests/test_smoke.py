"""CPU tests for tree-local labels and the Pi server. No weights or downloads."""
import json
import math
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
import socketserver

from PIL import Image

from restorejev.actions import POOL_23, ACTION_SPACE_24, factored_target_distribution
from restorejev.harness import Engine, Handler, rpc, configured_tools
from scripts.build_factored_labels import build_samples, backup_tree_values


class LabelTests(unittest.TestCase):
    def test_branch_backup(self):
        q = backup_tree_values({"root":0, "a":.15, "b":.05, "c":.5},
                              {"root":{"ridcp":"a","bright_shift":"b"}, "b":{"ridcp":"c"}})
        self.assertAlmostEqual(q["root"]["bright_shift"], .48)
        self.assertAlmostEqual(q["b"]["ridcp"], .49)
        self.assertAlmostEqual(q["root"]["ridcp"], .14)
        self.assertRaises(ValueError, backup_tree_values, {"n":1}, {"n":{"ridcp":"n"}})

    def test_same_id_different_trees(self):
        def tree(x):
            return dict(scores={"balanced":{"n":0,"c":x}}, edges={"n":{"ridcp":"c"}},
                        image_paths={"n":str(x)+".png"}, supervised_nodes={"balanced":["n"]})
        out = build_samples([tree(.05), tree(.5)], "balanced")
        for item, winner in zip(out, ["stop", "ridcp"], strict=True):
            p = item["questions"][0]["gold"]
            self.assertEqual(set(item["meta"]["actions"]), set(ACTION_SPACE_24))
            self.assertEqual(len(p), 24)
            self.assertAlmostEqual(sum(p), 1.)
            self.assertEqual(item["meta"]["actions"][p.index(max(p))], winner)

    def test_group_mass_and_valid_actions(self):
        # A low-probability group still ranks its tools by their gains.
        # Only HAT-L and OSEDiff have valid edges in this example.
        for mass in (0.01, 0.049, 0.05, 0.051, 0.80):
            with self.subTest(mass=mass):
                best = 0.03 * math.log(mass / (1 - mass))
                values = {"stop": 0., "hat_l_x1": best, "osediff_x1": best - 0.03}
                p = dict(zip(ACTION_SPACE_24, factored_target_distribution(values)))
                self.assertAlmostEqual(p["stop"], 1 - mass)
                self.assertAlmostEqual(p["hat_l_x1"] + p["osediff_x1"], mass)
                self.assertAlmostEqual(p["hat_l_x1"] / p["osediff_x1"], math.e)
                self.assertTrue(all(p[a] == 0 for a in p if a not in values))

    def test_single_valid_tool_receives_entire_group_mass(self):
        tree = dict(scores={"balanced": {"s": 0., "e": 0.}},
                    edges={"s": {"hat_l_x1": "e"}}, image_paths={"s": "input.png"},
                    supervised_nodes={"balanced": ["s"]})
        row, = build_samples([tree], "balanced")
        p = dict(zip(row["meta"]["actions"], row["questions"][0]["gold"]))
        # HAT-L gains -0.01 and STOP gains 0.08 at temperature 0.03.
        self.assertAlmostEqual(p["hat_l_x1"], 1 / (1 + math.exp(3)))
        self.assertEqual({a for a in p if p[a] > 0}, {"hat_l_x1", "stop"})
        self.assertAlmostEqual(sum(p.values()), 1.)

    def test_reference_examples(self):
        folder = Path(__file__).parent
        trees = [json.loads(s) for s in (folder / "tree.jsonl").read_text().splitlines()]
        expected = [json.loads(s) for s in (folder / "expected.jsonl").read_text().splitlines()]
        actual = build_samples(trees, "fidelity", seed=42)
        self.assertEqual(len(actual), len(expected))
        for row, ref in zip(actual, expected):
            self.assertEqual(row["meta"]["actions"], ref["meta"]["actions"])
            for value, target in zip(row["questions"][0]["gold"], ref["questions"][0]["gold"], strict=True):
                self.assertTrue(math.isclose(value, target, rel_tol=1e-10))

    def test_stopping_thresholds(self):
        for goal, threshold in zip(["fidelity","balanced","perceptual"], [.05,.08,.15]):
            t = dict(scores={goal:{"s":0,"e":threshold+.01}},edges={"s":{"ridcp":"e"}},
                     image_paths={"s":"input.png"},supervised_nodes={goal:["s"]})
            sample, = build_samples([t], goal)
            self.assertAlmostEqual(sample["meta"]["p_stop"], .5)


@dataclass
class Decision:
    action: str


class StopModel:
    def select_action(self, image, goal):
        assert goal == "balanced"
        return Decision("stop")

    def restore(self, image, apply, goal, max_steps, eta):
        assert max_steps == 6 and eta == 0
        return image, [self.select_action(image, goal)]


class ServerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        Image.new("RGB", (4, 3), (12, 12, 12)).save(self.root/"in.png")
        self.engine = Engine(self.root, StopModel(), {k:lambda x:x for k in POOL_23})

    def test_socket_stop_and_overwrite(self):
        addr = self.root/"srv"
        with socketserver.UnixStreamServer(str(addr), Handler) as srv:
            srv.engine = self.engine
            worker = Thread(target=srv.serve_forever, args=(.02,), daemon=True)
            worker.start()
            try:
                status = rpc(addr, {"op":"status"})
                self.assertTrue(status["ok"], status)
                self.assertFalse(status["result"]["missing"])
                req = dict(op="restore", image="in.png", output="out.png")
                self.assertEqual(rpc(addr, req)["result"]["termination"],"stop")
                self.assertFalse(rpc(addr, req)["ok"])
                self.assertEqual(rpc(addr, dict(op="decide", image="in.png"))["result"]["action"],"stop")
            finally:
                srv.shutdown()
                worker.join()

    def test_boundaries(self):
        req = dict(op="restore", image="in.png", output="../out.png")
        self.assertRaisesRegex(ValueError, "outside", self.engine.request, req)
        self.engine.tools = {}
        req["output"]="out.png"
        self.assertRaisesRegex(ValueError, "Incomplete", self.engine.request, req)
        self.assertFalse((self.root/"out.png").exists())

    def test_cpu_tool(self):
        engine = Engine(self.root, None, configured_tools())
        if "bright_shift" not in engine.tools:
            self.skipTest("Optional OpenCV unavailable")
        engine.request(dict(op="apply", image="in.png", output="light.png", tool="bright_shift"))
        with Image.open(self.root/"light.png") as im:
            self.assertEqual(im.getpixel((0,0)), (52,52,52))


if __name__ == "__main__":
    unittest.main()
