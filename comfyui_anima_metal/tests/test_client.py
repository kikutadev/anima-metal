import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location("anima_client",Path(__file__).resolve().parents[1]/"client.py")
client=importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)

class ClientTests(unittest.TestCase):
    def test_file_signature_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.safetensors"
            path.write_bytes(b"one")
            before=client.file_signature(path)
            replacement=path.with_suffix(".tmp")
            replacement.write_bytes(b"two")
            os.utime(replacement,ns=(before[2],before[2]))
            replacement.replace(path)
            self.assertNotEqual(before,client.file_signature(path))

    def test_binary_without_tokenizers(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            exe=root/"bin"
            exe.touch()
            exe.chmod(0o700)
            with patch.dict(os.environ,{"ANIMA_METAL_BIN":str(exe),"ANIMA_METAL_QWEN_TOKENIZER":str(root/"missing"),"ANIMA_METAL_T5_TOKENIZER":str(root/"missing2"),"ANIMA_RESEARCH":"1"}):
                self.assertEqual(client.binary(),exe.resolve())
                with self.assertRaises(RuntimeError):
                    client.engine()
                self.assertNotIn("ANIMA_RESEARCH",client.child_env())
                self.assertNotIn("ANIMA_METAL_BIN",client.child_env())

    def test_commands(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/"adapter.safetensors"
            a.touch()
            base=["bin","qwen","dit","vae","qt","tt","positive","negative","output",256,384,4,42]
            single=client.command(*base,1,"euler",1,[])
            self.assertEqual(single[1],"generate")
            self.assertNotIn("--negative-prompt=negative",single)
            batch=client.command(*base,4.5,"er_sde",2,[(a,-0.4),(a,0.8)])
            self.assertEqual(batch[1],"generate-batch")
            self.assertEqual(batch[11],"42,43")
            self.assertIn("--negative-prompt=negative",batch)
            self.assertEqual(batch[-4:],[f"--lora={a}","--lora-scale=-0.4",f"--lora={a}","--lora-scale=0.8"])

    def test_invalid_inputs(self):
        for w,h,steps,seed,cfg,sampler,count in [(17,16,4,42,1,"euler",1),(16,16,0,42,1,"euler",1),(16,16,4,2**64-1,1,"euler",2),(16,16,4,42,float("nan"),"euler",1),(16,16,4,42,1,"invalid",1)]:
            with self.assertRaises(ValueError):
                client.validate(w,h,steps,seed,cfg,sampler,count,[])

    def test_latent_layout(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"latent.f32"
            raw=np.arange(16*2*4,dtype="<f4")
            raw.tofile(p)
            out=client.read_native_latent(p,32,16)
            self.assertEqual(out.shape,(16,1,2,4))
            self.assertEqual(out[1,0,0,0],8)
            p.write_bytes(b"short")
            with self.assertRaisesRegex(RuntimeError,"byte length"):
                client.read_native_latent(p,32,16)
            raw[0]=np.nan
            raw.tofile(p)
            with self.assertRaisesRegex(RuntimeError,"values"):
                client.read_native_latent(p,32,16)

    def test_failure_and_progress(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"log"
            progress=[]
            client.run([sys.executable,"-c","import time; print('{\\\"step\\\":1,\\\"sigma\\\":0.5}',flush=True); time.sleep(0.4)"],p,lambda:None,lambda x,y:progress.append((x,y)),2)
            self.assertIn((1,2),progress)
            self.assertEqual(progress[-1],(2,2))
            with self.assertRaisesRegex(RuntimeError,"diagnostic"):
                client.run([sys.executable,"-c","import sys; print('diagnostic');sys.exit(3)"],p,lambda:None,lambda x,y:None,2)

    def test_interrupt_kills_child_group(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"log"
            marker=Path(d)/"late"
            ready=Path(d)/"ready"
            script="import subprocess,sys,time,pathlib; subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]); pathlib.Path(sys.argv[3]).touch(); time.sleep(30)"
            child="import signal,time,pathlib,sys; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(1.5); pathlib.Path(sys.argv[1]).touch()"
            def interrupt():
                if ready.exists():
                    raise InterruptedError("cancel")
            with self.assertRaises(InterruptedError):
                client.run([sys.executable,"-c",script,child,str(marker),str(ready)],p,interrupt,lambda x,y:None,2)
            time.sleep(1.6)
            self.assertFalse(marker.exists())

if __name__=="__main__": unittest.main()
