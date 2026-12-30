"""Exercise the batch CLI and the public DiffGenerator boundary."""

import collections
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[2] / "diffusion/npu/wan22_usp_batch.py"


class CLIBase(unittest.TestCase):
    def cli(self, *args, env=None, ok=True):
        p = subprocess.run(
            [sys.executable, str(CLI), *args],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=90,
        )
        self.assertEqual(p.returncode == 0, ok, p.stderr[-1400:] + p.stdout[-500:])
        return p.stdout if ok else p.stderr


class BatchTests(CLIBase):
    def test_screen_loads_once_per_configuration(self):
        plan = json.loads(self.cli("plan"))
        self.assertEqual((plan["loads"], plan["generations"]), (24, 54))
        counts: collections.Counter[str] = collections.Counter()
        for group in plan["groups"]:
            counts[group["phase"]] += len(group["cases"])
            if group["phase"] == "p0":
                self.assertEqual(len(group["cases"]), 4)
            if group["phase"] == "p1":
                self.assertEqual(len(group["cases"]), 2)
        self.assertEqual(counts, {"p0": 24, "p1": 24, "p2": 6})
        self.assertEqual(
            plan["groups"][0]["cases"],
            [
                "ti2v-2p-704x1280-29f",
                "ti2v-2p-704x1280-61f",
                "ti2v-2p-704x1280-81f",
                "ti2v-2p-512x1024-81f",
            ],
        )
        self.assertEqual(json.loads(self.cli("plan", "--skip-a14b-2"))["generations"], 46)
        plan = json.loads(self.cli("plan", "--phase", "p3", "--cases", "ti2v-2p-704x1280-81f"))
        self.assertEqual([g["variant"] for g in plan["groups"]], ["C1", "C2", "C2", "C1"])
        self.assertEqual(plan["generations"], 8)
        self.cli("plan", "--phase", "p3", ok=False)
        self.cli("plan", "--cases", "typo", ok=False)


@unittest.skipUnless(
    importlib.util.find_spec("numpy")
    and importlib.util.find_spec("skimage")
    and importlib.util.find_spec("PIL"),
    "requires numpy and scikit-image for RGB evidence",
)
class ExecutionTests(CLIBase):
    def setUp(self):
        root = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(root.cleanup)
        self.work = Path(root.name).resolve()
        self.out = self.work / "results"
        self.env = os.environ | {
            "PYTHONPATH": str(self.work),
            "PATH": f"{self.work}:{os.environ['PATH']}",
            "CANN_VERSION": "9.2.0",
            "TI2V_MODEL_PATH": str(self.work),
            "SGLANG_SRC": str(self.work),
            "MINDIESD_SRC": str(self.work),
            "CALLS": str(self.work / "calls"),
        }
        (self.work / "t2v").mkdir()
        (self.work / "i2v").mkdir()
        (self.work / "i2v/quant_model_description.json").write_text("{}")
        self.env.update(
            T2V_MODEL_PATH=str(self.work / "t2v"), I2V_MODEL_PATH=str(self.work / "i2v")
        )
        for f in (
            "torch_npu.py",
            "sglang/__init__.py",
            "mindiesd/__init__.py",
            "mindiesd/parallel/__init__.py",
            "mindiesd/parallel/state.py",
            "mindiesd/parallel/topology.py",
            "mindiesd/parallel/_layers.py",
            "mindiesd/parallel/_native_mxfp8.py",
            "mindiesd/parallel/distributed_mxfp8_attention.py",
            "mindiesd/layers/flash_attn/quant_flash_attn.py",
            "mindiesd/parallel/quantized_attention_wire.py",
            "mindiesd/layers/flash_attn/fused_infer_attention_score.py",
            "sglang/multimodal_gen/runtime/layers/attention/layer.py",
            "sglang/multimodal_gen/runtime/layers/attention/parallel/usp.py",
            "sglang/multimodal_gen/runtime/loader/fsdp_load.py",
            "sglang/multimodal_gen/runtime/models/dits/wanvideo.py",
            "sglang/multimodal_gen/runtime/layers/attention/backends/ascend_fa.py",
        ):
            path = self.work / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (self.work / "torch.py").write_text("""
import os
from types import SimpleNamespace
__version__ = "2.10.0"
npu = SimpleNamespace(is_available=lambda:True,device_count=lambda:len(os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')),get_device_name=lambda i:"Ascend950DT")
""")
        (self.work / "torch_npu.py").write_text('__version__ = "2.10.0.post7"')
        (self.work / "mindiesd/parallel/__init__.py").write_text(
            "ParallelState = supports_mxfp8_usp_reuse = distributed_mxfp8_attention = object"
        )
        for package in ("sglang", "mindiesd"):
            dist_info = self.work / f"{package}-1.0.dist-info"
            dist_info.mkdir()
            (dist_info / "METADATA").write_text(f"Name: {package}\nVersion: 1.0\n")
        git = self.work / "git"
        git.write_text("""#!/bin/bash
file=${!#}
file=${file#*:}
cat "$2/${file#python/}"
""")
        git.chmod(0o755)
        (self.work / "sglang/multimodal_gen/__init__.py").write_text("""
import json,os
from types import SimpleNamespace
def record(row):
    with open(os.environ['CALLS'],'a') as f: print(json.dumps(row), file=f)
class DiffGenerator:
    @classmethod
    def from_pretrained(cls,**kwargs):
        record(['load',kwargs])
        inst=cls()
        inst.seen=set()
        inst.cfg=kwargs
        return inst
    def generate(self,sampling_params_kwargs):
        sample=sampling_params_kwargs
        cfg=self.cfg['attention_backend_config']
        n=sample['num_frames']
        steps=sample['num_inference_steps']
        record(['call',n,steps])
        if os.getenv('FAIL')==str(n):raise RuntimeError('interrupted')
        if cfg['precision']=='mxfp8':
            print("Using Ascend FA: provider=mindiesd, precision=mxfp8, fp8_fa_mode=None, qk_rotation=True, head_chunk_size=4")
        comm=cfg.get('comm_dtype')=='mxfp8'
        if comm and not os.getenv('NO_PATH') and (sample['height'],n) not in self.seen:
            self.seen.add((sample['height'],n))
            stride,heads=(16,40) if self.cfg['model_path'].endswith(('t2v','i2v')) else (32,24)
            tokens=((n-1)//4+1)*(sample['height']//stride)*(sample['width']//stride)//self.cfg['num_gpus']
            print(f"USP backend=mindiesd precision=mxfp8 comm_dtype=mxfp8 qkv_shape=1x{tokens}x{heads}x128 reason=none exchange=reuse")
        import numpy as np
        pixels=np.full((n,sample['height'],sample['width'],3),int(comm and 'DIFF' in os.environ),dtype=np.uint8)
        return SimpleNamespace(frames=pixels,metrics=dict(total_duration_ms=18 if comm else 20,
            stages={'DenoisingStage':12 if comm else 15},steps=[1]*steps,warmup_failed=False))
    def shutdown(self):record(['shutdown'])
""")

    def calls(self):
        return [json.loads(l) for l in (self.work / "calls").read_text().splitlines()]

    def execute(self, *args, **opts):
        return self.cli(
            "run",
            "--root",
            str(self.out),
            "--devices",
            "0",
            "1",
            "--cases",
            "ti2v-2p-704x1280-29f",
            "ti2v-2p-704x1280-61f",
            *args,
            env=self.env,
            **opts,
        )

    def test_missing_parallel_entry_stops_before_load(self):
        (self.work / "mindiesd/parallel/__init__.py").write_text("")
        self.execute(ok=False)
        self.assertFalse((self.work / "calls").exists())
        log = next(self.out.glob("runs/*/attempt-*/run.log"))
        self.assertIn("mindiesd.parallel.ParallelState", log.read_text())

    def test_resume_shapes(self):
        self.env["FAIL"] = "61"
        self.execute(ok=False)
        del self.env["FAIL"]
        self.execute()
        rows = self.calls()
        self.assertEqual(
            [r[1:] for r in rows if r[0] == "call"],
            [[29, 4], [29, 10], [61, 4], [61, 4], [61, 10], [29, 4], [29, 10], [61, 4], [61, 10]],
        )
        self.assertEqual(len([r for r in rows if r[0] == "load"]), 3)
        self.assertEqual(rows[-1], ["shutdown"])
        self.execute()
        self.assertEqual(rows, self.calls())

    def test_raw_evidence_and_report(self):
        self.execute()
        self.cli("report", "--root", str(self.out))
        report = json.loads((self.out / "summary.json").read_text())
        self.assertTrue(report["complete"])
        self.assertTrue(report["versions"]["SGLANG_REV"].startswith("28e3d3a68b4"))
        self.assertTrue(report["versions"]["MINDIESD_REV"].startswith("0cb876f"))
        self.assertEqual(report["cases"][0]["runs"]["C2"][0]["route"], "parallel-reuse")
        self.assertEqual(report["generations"], 4)
        self.assertEqual(report["loads"], 2)
        self.assertNotIn(str(self.work), (self.out / "summary.md").read_text())
        row = report["cases"][0]
        self.assertEqual(row["comparisons"]["C1-C2"]["e2e"]["saved_pct"], 10)
        self.assertEqual(row["comparisons"]["C1-C2"]["denoise"]["saved_pct"], 20)
        self.assertEqual(row["comparisons"]["C1-C2"]["status"], "screen")
        self.assertEqual(row["comparisons"]["C1-C2"]["MaxDiff"], 0)
        path = next(self.out.glob("runs/*C2/attempt-*/run.log"))
        log = path.read_text()
        path.write_text(log.replace("exchange=reuse", "exchange=reuse algorithm=B"))
        self.cli("report", "--root", str(self.out), ok=False)
        path.write_text("USP backend=mindiesd exchange=dequant")
        self.cli("report", "--root", str(self.out), ok=False)
        self.assertFalse(json.loads((self.out / "summary.json").read_text())["complete"])

    def test_previous_parallel_batch_is_read_only(self):
        self.execute()
        previous_sglang = "ccfc097948258aa677a8fdcac1617fa1dea98a6a"
        for sglang, previous in (
            ("165c989673205a85182410bf9f1c0558ac99819f", "0cb876f5663192ec2e13c32cd7629dea7cd7c0c1"),
            ("df880e91a779bb12e7250483a803de4d42083a18", "42b32399b7fb53403bc555e0692cb54618435141"),
            (previous_sglang, "9464e83dc9c017784731fdbcc3e9e7b6b2b97a29"),
            (previous_sglang, "b42169acf8b93ceaf8a93cda433c2c9819e72db9"),
        ):
            with self.subTest(mindiesd=previous):
                plan = self.out / "plan.json"
                cfg = json.loads(plan.read_text())
                cfg.update(sglang=sglang, mindiesd=previous)
                plan.write_text(json.dumps(cfg))
                for path in self.out.glob("runs/*/attempt-*/*/*/result.json"):
                    rec = json.loads(path.read_text())
                    rec["versions"].update(SGLANG_REV=sglang, MINDIESD_REV=previous)
                    path.write_text(json.dumps(rec))
                self.cli("report", "--root", str(self.out))
                self.assertIn(previous[:11], (self.out / "summary.md").read_text())
                self.assertIn("不一致", self.execute(ok=False))

    def test_p3_repeats_and_order(self):
        self.cli(
            "run",
            "--root",
            str(self.out),
            "--phase",
            "p3",
            "--devices",
            "0",
            "1",
            "--cases",
            "ti2v-2p-704x1280-29f",
            env=self.env,
        )
        report = json.loads((self.out / "summary.json").read_text())
        self.assertEqual((report["generations"], report["loads"]), (8, 4))
        row = report["cases"][0]
        self.assertEqual(row["comparisons"]["C1-C2"]["status"], "faster")
        self.assertEqual([r[2] for r in self.calls() if r[0] == "call"], [4, 10, 10] * 4)
        # With block drift, adjacent pairs win 4/4 but crossing blocks wins only 2/4.
        timings = {
            1: [(4229, 2370), (4131, 2376)],
            2: [(4041, 2250), (4105, 2304)],
            3: [(3884, 2236), (3860, 2202)],
            4: [(4035, 2327), (4026, 2311)],
        }
        for path in self.out.glob("runs/*/attempt-*/*/*/result.json"):
            rec = json.loads(path.read_text())
            e2e, denoise = timings[rec["group"]["block"]][rec["trial"] - 1]
            rec["metrics"]["total_duration_ms"] = e2e
            rec["metrics"]["stages"]["DenoisingStage"] = denoise
            rec["timing_ms"] = {"e2e": e2e, "denoise": denoise}
            path.write_text(json.dumps(rec))
        self.cli("report", "--root", str(self.out))
        refreshed = json.loads((self.out / "summary.json").read_text())
        comp = refreshed["cases"][0]["comparisons"]["C1-C2"]
        self.assertEqual(comp["e2e"]["wins"], 4)
        self.assertEqual(comp["e2e"]["paired_ms"], [188, 26, 151, 166])
        self.assertEqual(comp["denoise"]["paired_ms"], [120, 72, 91, 109])
        self.assertEqual(comp["status"], "overlap")
        self.assertEqual(len(comp["pixels"]), 7)

        # A matched pair can agree with itself but drift from the initial reference.
        import numpy as np

        for tag, i in (("C1", 3), ("C2", 1)):
            path = self.out / row["runs"][tag][i]["path"] / "frames.npy"
            rgb = np.load(path, mmap_mode="r+")
            rgb[0, 0, 0, 0] = 1
            rgb.flush()
        self.cli("report", "--root", str(self.out), ok=False)

    def test_rejects_missing_or_wrong_path(self):
        self.env["NO_PATH"] = "1"
        self.execute(ok=False)
        self.assertFalse(list(self.out.glob("runs/*C2/attempt-*/*/*/completed")))
        self.assertEqual(len(list(self.out.glob("runs/*C1/attempt-*/*/*/completed"))), 2)
        self.env["CANN_VERSION"] = "changed"
        self.assertIn("不一致", self.execute(ok=False))

    def test_control_and_offline_groups(self):
        cmd = [
            "run",
            "--root",
            str(self.out),
            "--devices",
            "0",
            "1",
            "--cases",
            "ti2v-2p-704x1280-81f",
            "i2v-2p-512x1024-81f",
        ]
        for phase in ("p0", "p1", "p2"):
            self.cli(*cmd, "--phase", phase, env=self.env)
        self.cli("report", "--root", str(self.out))
        rows = {r["case"]: r for r in json.loads((self.out / "summary.json").read_text())["cases"]}
        controls = rows["ti2v-2p-704x1280-81f"]["comparisons"]
        self.assertEqual(set(controls), {"C1-C2", "Ref-C0", "C0-C1", "Ref-C2"})
        self.assertEqual(controls["Ref-C2"]["status"], "control")
        calls = [r[1] for r in self.calls() if r[0] == "load"]
        self.assertEqual(
            [x.get("quantization") for x in calls], ["mxfp8", "mxfp8", None, None, None, "mxfp8"]
        )
        self.assertEqual(calls[0]["attention_backend_config"], {"precision": "mxfp8"})
        self.assertEqual(
            calls[1]["attention_backend_config"], {"precision": "mxfp8", "comm_dtype": "mxfp8"}
        )
        for item in calls[-2:]:
            self.assertEqual(item["attention_backend_config"], {"precision": "bf16"})
        self.assertEqual(len(list(self.out.rglob("input.png"))), 2)
        self.assertEqual(controls["Ref-C0"]["pixels"][0]["SSIM"], 1.0)
        self.assertEqual(controls["C1-C2"]["status"], "screen")

    def test_incomplete_result_fails_closed(self):
        self.execute()
        path = next(self.out.rglob("result.json"))
        rec = json.loads(path.read_text())
        rec["metrics"]["steps"] = []
        path.write_text(json.dumps(rec))
        self.cli("report", "--root", str(self.out), ok=False)
        self.assertFalse(json.loads((self.out / "summary.json").read_text())["complete"])
        self.assertIn("计时记录无效", self.execute(ok=False))
