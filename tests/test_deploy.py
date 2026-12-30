"""No network, remote processes, credentials, or production checkpoints."""
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from restorejev.toolbox import ToolPool
from restorejev.actions import POOL_23
from restorejev.harness import CPU

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from fetch_tools import ADAPTER_REPO, extract_selected, fetch_adapter
from tool_config import make_specs
import deploy


class AdapterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / "adapter"
        self.files = {"adapter_model.safetensors": b"test weights",
                      "adapter_config.json": b"config", "scoring_head.json": b"head"}
        self.checks = {k: hashlib.sha256(v).hexdigest() for k, v in self.files.items()}
        self.downloaded = []

    def download(self, *, repo_id, filename, local_dir, token):
        self.assertEqual(repo_id, "W2GenAI/RestoreJev")
        self.assertIs(token, False)
        target = Path(local_dir) / filename
        target.write_bytes(self.files[filename])
        self.downloaded.append(filename)
        return str(target)

    def test_fetch_partial_and_reuse(self):
        self.dest.mkdir()
        (self.dest / "adapter_config.json").write_bytes(b"config")
        hub = SimpleNamespace(hf_hub_download=self.download)
        with patch.dict(sys.modules, huggingface_hub=hub):
            fetch_adapter(self.dest, self.checks)
            fetch_adapter(self.dest, self.checks)
        self.assertEqual(self.downloaded, ["scoring_head.json", "adapter_model.safetensors"])
        self.assertEqual({f.name: f.read_bytes() for f in self.dest.iterdir()}, self.files)

    def test_do_not_publish_bad_download_or_overwrite_local_files(self):
        self.files["adapter_config.json"] = b"damaged"
        hub = SimpleNamespace(hf_hub_download=self.download)
        with patch.dict(sys.modules, huggingface_hub=hub):
            with self.assertRaisesRegex(SystemExit, "SHA-256"):
                fetch_adapter(self.dest, self.checks)
            self.assertEqual(list(self.dest.iterdir()), [])
            existing = self.dest / "scoring_head.json"
            existing.write_bytes(b"custom")
            with self.assertRaisesRegex(SystemExit, "SHA-256"):
                fetch_adapter(self.dest, self.checks)
        self.assertEqual(existing.read_bytes(), b"custom")
        self.assertEqual(self.downloaded, ["adapter_config.json"])

    def test_offline_and_explicit_paths_never_fetch(self):
        for allow_download, explicit in [(False, ""), (True, "1")]:
            with patch.dict(os.environ, RJ_ADAPTER=str(self.dest), RJ_LOCAL_ADAPTER=explicit):
                with patch.object(deploy, "downloader") as network:
                    with self.assertRaisesRegex(SystemExit, "Missing file"):
                        deploy.ensure_adapter(self.root, allow_download)
                    network.assert_not_called()
        self.assertFalse(self.dest.exists())


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.pack = self.base/"input.tar.gz"
        self.dest = self.base/"weights"
        self.expected = {"Net/file": hashlib.sha256(b"test").hexdigest()}

    def make(self, link=False):
        with tarfile.open(self.pack, "w:gz") as writer:
            for path in ("../outside", "pretrained_ckpts/other", "./pretrained_ckpts/Net/file"):
                member = tarfile.TarInfo(path)
                if link and path.endswith("file"):
                    member.type = tarfile.SYMTYPE
                    member.linkname = "../outside"
                else:
                    member.size = 4
                writer.addfile(member, io.BytesIO(b"test"))

    def test_extract_only_required_members(self):
        self.make()
        extract_selected(self.pack, self.dest, self.expected)
        self.assertEqual((self.dest/"Net/file").read_bytes(), b"test")
        self.assertFalse((self.base/"outside").exists())
        self.assertFalse((self.dest/"other").exists())
        extract_selected(self.pack, self.dest, self.expected)

    def test_reject_wrong_digest_and_symlinks(self):
        self.make()
        with self.assertRaisesRegex(ValueError, "Wrong SHA"):
            extract_selected(self.pack, self.dest, {"Net/file": "0"*64})
        self.assertFalse((self.dest/"Net/file").exists())
        self.make(link=True)
        with self.assertRaisesRegex(ValueError, "Invalid toolbox"):
            extract_selected(self.pack, self.dest, self.expected)

    def test_reject_destination_escape(self):
        self.make()
        self.dest.mkdir()
        (self.dest/"Net").symlink_to(self.base, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            extract_selected(self.pack, self.dest, self.expected)


class DeployTests(unittest.TestCase):
    def test_install_only_sets_up_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, RJ_HOME=tmp, RJ_DEVICE="cpu"), \
                patch.object(sys, "argv", ["deploy.py", "install"]), \
                patch.object(deploy, "checkout") as checkout, \
                patch.object(deploy, "environment") as install, \
                patch.object(deploy, "ensure_adapter") as adapter, \
                patch.object(deploy, "run") as run, patch.object(deploy, "launch") as launch:
            self.addCleanup(os.chdir, os.getcwd())
            deploy.main()
            self.assertEqual({c.args[0] for c in checkout.call_args_list}, {"4K", "PISA", "SWIFT"})
            specs = {c.args[1]: c.args[2:] for c in install.call_args_list}
            self.assertEqual(set(specs), {".venv", ".venv-diffusion"})
            self.assertIn("requirements.txt", specs[".venv"])
            self.assertIn(os.environ["RJ_SWIFT"], specs[".venv"])
            self.assertIn("scripts/requirements/diffusion.txt", specs[".venv-diffusion"])
            adapter.assert_not_called()
            run.assert_not_called()
            launch.assert_not_called()

    def test_download_directory_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp).resolve() / "my weights"
            env = {k: v for k, v in os.environ.items() if not k.startswith("RJ_")}
            cmd = [sys.executable, "-m", "tools.download_weights", "--dry-run", "--dest", str(dest)]
            plan = subprocess.check_output(cmd, cwd=ROOT, env=env, text=True)
            for subdir in ("RestoreJev-HF", "qwen", "pretrained_ckpts", "sd21", "bert"):
                self.assertIn(str(dest / subdir), plan)
            self.assertFalse(dest.exists())
            with patch.dict(os.environ, dict(env, RJ_WEIGHT_DIR=str(dest)), clear=True):
                deploy.paths(Path(tmp))
                self.assertEqual(os.environ["RJ_ADAPTER"], str(dest / "RestoreJev-HF"))
                self.assertEqual(os.environ["RJ_WEIGHTS"], str(dest / "pretrained_ckpts"))
                self.assertNotIn("RJ_LOCAL_WEIGHTS", os.environ)

    def test_single_image_example(self):
        from dataclasses import dataclass
        from PIL import Image
        import inference

        @dataclass
        class Step:
            action: str

        class Router:
            def __init__(self, checkpoint, base_model):
                self.paths = checkpoint, base_model

            def restore(self, image, apply, goal, max_steps, eta):
                return apply(image, "bright_shift"), [Step("bright_shift"), Step("stop")]

        tools = {name: lambda image: image for name in POOL_23}
        tools["bright_shift"] = lambda image: Image.new("RGB", image.size, "white")
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(sys.modules, {"restorejev.router": SimpleNamespace(RestoreJevRouter=Router)}), \
                patch("restorejev.harness.configured_tools", return_value=tools), \
                patch.dict(os.environ, RJ_ADAPTER="adapter", RJ_QWEN="base"):
            source = ROOT / "assets/t0_s0.jpg"
            dest = Path(tmp).resolve() / "outputs" / "example.png"
            result = inference.restore(source, dest, "balanced")
            self.assertEqual(result["termination"], "stop")
            self.assertEqual(result["goal"], "balanced")
            self.assertEqual(result["steps"], [{"action": "bright_shift"}, {"action": "stop"}])
            with Image.open(source) as im, Image.open(dest) as out:
                self.assertEqual(out.size, im.size)
                self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))
            with self.assertRaisesRegex(ValueError, "new PNG"):
                inference.restore(source, dest, "balanced")

    def test_prefetch_never_starts_server_or_requires_cuda(self):
        for flags, want_adapter, tools in [
            ([], True, "all"), (["--adapter-only"], True, None), (["--core"], False, "core")
        ]:
            with self.subTest(flags=flags), patch.dict(os.environ), \
                    patch.object(sys, "argv", ["deploy.py", "weights", *flags]), \
                    patch.object(deploy, "ensure_adapter") as adapter, \
                    patch.object(deploy, "downloader", return_value="python"), \
                    patch.object(deploy, "run") as run, patch.object(deploy, "launch") as launch:
                self.addCleanup(os.chdir, os.getcwd())
                deploy.main()
                self.assertEqual(adapter.called, want_adapter)
                if tools:
                    run.assert_called_once_with("python", "scripts/fetch_tools.py", tools)
                else:
                    run.assert_not_called()
                launch.assert_not_called()

    def test_plan_is_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, RJ_HOME=str(Path(tmp)/"unused"))
            result = subprocess.check_output(["bash","scripts/deploy.sh","plan"], cwd=ROOT, env=env, text=True)
            self.assertIn("4KAgent", result)
            self.assertIn(ADAPTER_REPO, result)
            core = subprocess.check_output(["bash","scripts/deploy.sh","plan","--core"], cwd=ROOT, env=env, text=True)
            self.assertNotIn(ADAPTER_REPO, core)
            self.assertFalse(Path(env["RJ_HOME"]).exists())

    def test_full_and_core(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("Install the tools environment to check YAML")
        env = {"RJ_"+k:"/local/"+k for k in ("PISA","SD","4K","BERT","TOOL_PY","DIFF_PY","WEIGHTS")}
        env["RJ_DEVICE"] = "cuda"
        full, files = make_specs(env, "all")
        core, subset = make_specs(env, "core")
        self.assertEqual(set(full), set(POOL_23)-set(CPU))
        self.assertEqual(set(full)-set(core), {"osediff_x1", "pisasr_x1"})
        self.assertEqual((len(files),len(subset)),(22,19))
        self.assertTrue(all(s["python"] == env["RJ_TOOL_PY"] for s in core.values()))
        self.assertEqual(full["osediff_x1"]["python"],env["RJ_DIFF_PY"])

    def test_worker_reuse_and_eviction(self):
        with patch("restorejev.toolbox.Worker") as cls:
            pool = ToolPool({"a":{}, "b":{}}, keep=1)
            a = pool.get("a")
            self.assertIs(a, pool.get("a"))
            pool.get("b")
            self.assertEqual(cls.call_count,2)
            a.close.assert_called_once()
            pool.close()
            self.assertFalse(pool.running)
