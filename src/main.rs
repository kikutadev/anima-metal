mod anchor;
mod backend_config;
mod benchmarks;
mod cli;
mod config;
mod denoise;
mod denoise_step;
mod geometry;
mod gpu;
mod lora;
mod metrics;
mod model;
mod pipeline;
mod predictor;
mod region;
mod sampler;
#[cfg(test)]
mod tests;
mod text;
mod vae;
mod vfx;
mod workspace;
use anyhow::{bail, ensure, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use metal::{
    Buffer, CommandBufferRef, CompileOptions, ComputePipelineState, Device, MTLCommandBufferStatus,
    MTLResourceOptions, MTLSize,
};
use safetensors::{Dtype, SafeTensors};
use serde_json::{json, Value};
use std::{collections::HashMap, ffi::c_void, fs, path::Path, time::Instant};
const D: usize = 2048;
const H: usize = 16;
const MLP: usize = 8192;
fn size(x: usize, y: usize) -> MTLSize {
    MTLSize::new(x as u64, y as u64, 1)
}
fn words(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|x| u16::from_le_bytes([x[0], x[1]]))
        .collect()
}
fn half_words(b: &[u8]) -> Vec<u16> {
    words(b)
        .into_iter()
        .map(|v| f16::from_f32(bf16::from_bits(v).to_f32()).to_bits())
        .collect()
}
fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

use backend_config::{BackendOptions, NagSettings};
use benchmarks::*;
use config::{DenoiseOptions, Environment, GridTransition, Refinement, SamplerKind};
use denoise::denoise;
use geometry::*;
use gpu::*;
use metrics::memory_report;
use model::*;
use pipeline::*;
use workspace::*;

fn main() {
    objc::rc::autoreleasepool(|| {
        if let Err(e) = cli::run() {
            eprintln!("{e:#}");
            std::process::exit(1)
        }
    })
}
