"""Resident subprocess protocol; no PyTorch DiT allocation."""
import contextlib
import json
import logging
import os
import select
import subprocess
import tempfile

import numpy as np
import torch
from comfy import model_management
from .client import child_env

class Predictor:
    def __init__(self, command):
        self.command = command
        self.child = None
        self.contexts=[]

    @contextlib.contextmanager
    def session(self):
        if self.child is not None:
            raise RuntimeError("Anima predictor session already active")
        self.contexts.clear()
        with tempfile.TemporaryFile() as log:
            self.child = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=log, bufsize=0, env=child_env())
            try:
                os.set_blocking(self.child.stdin.fileno(), False)
                os.set_blocking(self.child.stdout.fileno(), False)
                if self.read(6) != b"ready\n":
                    raise RuntimeError("Native predictor startup failed")
                yield self
            except (EOFError, BrokenPipeError, RuntimeError) as exc:
                if self.child.poll() is not None or isinstance(exc, (EOFError, BrokenPipeError)):
                    log.seek(0)
                    raise RuntimeError("Anima predictor failed: " + log.read().decode(errors="replace")[-8192:]) from exc
                raise
            finally:
                child, self.child = self.child, None
                self.contexts.clear()
                try:
                    child.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                child.stdout.close()
                log.seek(0)
                if child.returncode == 0:
                    logging.info("Anima Metal predictor: %s",log.read().decode(errors="replace")[-8192:])

    def read(self, size):
        result = bytearray(size)
        view = memoryview(result)
        fd = self.child.stdout.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([fd], [], [], 0.25)[0]:
                try:
                    n = os.readv(fd, [view[:65536]])
                except BlockingIOError:
                    continue
                if not n:
                    raise EOFError("Native predictor closed stdout")
                view = view[n:]
        return result

    def write(self, data):
        view = memoryview(data).cast("B")
        fd = self.child.stdin.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([], [fd], [], 0.25)[1]:
                try:
                    n = os.write(fd, view[:65536])
                except BlockingIOError:
                    continue
                if not n:
                    raise EOFError("Native predictor closed stdin")
                view = view[n:]

    def evaluate(self, x, sigma, context):
        if self.child is None:
            raise RuntimeError("Anima predictor session is not active")
        if x.ndim!=5 or tuple(x.shape[:3])!=(1,16,1) or not all(2<=d<=512 and d%2==0 for d in x.shape[-2:]):
            raise ValueError("Invalid Anima predictor geometry")
        if context.ndim!=3 or context.shape[0]!=1 or context.shape[2]!=1024 or not 1<=context.shape[1]<=4096:
            raise ValueError("Invalid Anima predictor context")
        if not np.isfinite(float(sigma)) or not 0<=float(sigma)<=1:
            raise ValueError("Invalid Anima predictor sigma")
        _, _, _, h, w = x.shape
        ctx = context.detach().cpu().to(torch.bfloat16).contiguous().view(torch.int16).numpy().astype("<i2",copy=False)
        latent = x.detach().cpu().float().contiguous().numpy().astype("<f4",copy=False)
        if not np.isfinite(latent).all() or np.any((ctx.view(np.uint16) & 0x7f80)==0x7f80):
            raise ValueError("Nonfinite Anima predictor input")
        slot=next((i for i,previous in enumerate(self.contexts) if np.array_equal(previous,ctx)),None)
        header=dict(width=w*8,height=h*8,tokens=context.shape[1],sigma=float(sigma),context_slot=slot)
        self.write(json.dumps(header,allow_nan=False).encode()+b"\n")
        self.write(latent)
        if slot is None:self.write(ctx)
        raw = self.read(16*h*w*4)
        out = np.frombuffer(raw,dtype="<f4").reshape(1,16,1,h,w)
        if not np.isfinite(out).all():
            raise RuntimeError("Nonfinite native velocity")
        if slot is None:
            self.contexts.insert(0,ctx.copy())
            del self.contexts[2:]
        else:
            self.contexts.insert(0,self.contexts.pop(slot))
        return torch.from_numpy(out).to(x.device)
