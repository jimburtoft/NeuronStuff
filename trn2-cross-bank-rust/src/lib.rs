//! Minimal, dependency-free access to the Neuron runtime (`libnrt`) for the cross-bank examples.
//!
//! `libnrt` is opened with `dlopen` at run time, so this crate builds on any Linux host; it only
//! needs a Neuron device and runtime when a binary actually runs. Only the handful of `nrt_*`
//! calls these examples use are bound. Signatures follow `nrt.h` / `nrt_experimental.h` from
//! `aws-neuronx-runtime-lib`.
//!
//! Every example verifies its own results bit-for-bit. A copy or bind that "succeeds" but moves
//! the wrong bytes must not be reported as a pass.

#![allow(non_camel_case_types)]

use std::collections::BTreeSet;
use std::ffi::{c_char, c_void, CStr, CString};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------------
// Raw FFI
// ---------------------------------------------------------------------------------------------
#[repr(C)]
pub struct nrt_model_t {
    _p: [u8; 0],
}
#[repr(C)]
pub struct nrt_tensor_t {
    _p: [u8; 0],
}
#[repr(C)]
pub struct nrt_tensor_set_t {
    _p: [u8; 0],
}

const PLACEMENT_DEVICE: i32 = 0;
const FRAMEWORK_NO_FW: i32 = 1;
const USAGE_INPUT: i32 = 0;
const USAGE_OUTPUT: i32 = 1;

#[repr(C)]
struct nrt_tensor_info_t {
    name: [c_char; 256],
    usage: i32,
    size: usize,
    dtype: i32,
    shape: *mut u32,
    ndim: u32,
}

#[repr(C)]
struct nrt_tensor_info_array_t {
    tensor_count: u64,
    // followed by `tensor_count` nrt_tensor_info_t
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct nrt_tensor_device_allocation_info_t {
    physical_address: u64,
    size: usize,
    hbm_index: i32,
}

#[repr(C)]
struct nrt_version_t {
    rt_major: u64,
    rt_minor: u64,
    rt_patch: u64,
    rt_maintenance: u64,
    rt_detail: [c_char; 128],
    git_hash: [c_char; 64],
}

struct Api {
    init: unsafe extern "C" fn(i32, *const c_char, *const c_char) -> i32,
    close: unsafe extern "C" fn(),
    get_version: unsafe extern "C" fn(*mut nrt_version_t, usize) -> i32,
    visible_vnc_count: unsafe extern "C" fn(*mut u32) -> i32,
    status_str: unsafe extern "C" fn(i32) -> *const c_char,
    load: unsafe extern "C" fn(*const c_void, usize, i32, i32, *mut *mut nrt_model_t) -> i32,
    unload: unsafe extern "C" fn(*mut nrt_model_t) -> i32,
    tensor_info: unsafe extern "C" fn(*mut nrt_model_t, *mut *mut nrt_tensor_info_array_t) -> i32,
    free_tensor_info: unsafe extern "C" fn(*mut nrt_tensor_info_array_t) -> i32,
    t_alloc: unsafe extern "C" fn(i32, i32, usize, *const c_char, *mut *mut nrt_tensor_t) -> i32,
    t_free: unsafe extern "C" fn(*mut *mut nrt_tensor_t),
    t_read: unsafe extern "C" fn(*const nrt_tensor_t, *mut c_void, usize, usize) -> i32,
    t_write: unsafe extern "C" fn(*mut nrt_tensor_t, *const c_void, usize, usize) -> i32,
    t_copy: unsafe extern "C" fn(*const nrt_tensor_t, usize, *mut nrt_tensor_t, usize, usize) -> i32,
    t_alloc_info: unsafe extern "C" fn(*const nrt_tensor_t, *mut nrt_tensor_device_allocation_info_t) -> i32,
    set_alloc: unsafe extern "C" fn(*mut *mut nrt_tensor_set_t) -> i32,
    set_destroy: unsafe extern "C" fn(*mut *mut nrt_tensor_set_t),
    set_add: unsafe extern "C" fn(*mut nrt_tensor_set_t, *const c_char, *mut nrt_tensor_t) -> i32,
    execute: unsafe extern "C" fn(*mut nrt_model_t, *const nrt_tensor_set_t, *mut nrt_tensor_set_t) -> i32,
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = libc::dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("libnrt is missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

impl Api {
    fn open() -> Result<Self, String> {
        let candidates = ["libnrt.so.1", "/opt/aws/neuron/lib/libnrt.so.1"];
        let mut h = std::ptr::null_mut();
        for c in candidates {
            let cs = CString::new(c).unwrap();
            h = unsafe { libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !h.is_null() {
                break;
            }
        }
        if h.is_null() {
            return Err(format!("could not dlopen libnrt (tried {candidates:?}); is aws-neuronx-runtime-lib installed?"));
        }
        unsafe {
            Ok(Self {
                init: sym(h, "nrt_init")?,
                close: sym(h, "nrt_close")?,
                get_version: sym(h, "nrt_get_version")?,
                visible_vnc_count: sym(h, "nrt_get_visible_vnc_count")?,
                status_str: sym(h, "nrt_get_status_as_str")?,
                load: sym(h, "nrt_load")?,
                unload: sym(h, "nrt_unload")?,
                tensor_info: sym(h, "nrt_get_model_tensor_info")?,
                free_tensor_info: sym(h, "nrt_free_model_tensor_info")?,
                t_alloc: sym(h, "nrt_tensor_allocate")?,
                t_free: sym(h, "nrt_tensor_free")?,
                t_read: sym(h, "nrt_tensor_read")?,
                t_write: sym(h, "nrt_tensor_write")?,
                t_copy: sym(h, "nrt_tensor_copy")?,
                t_alloc_info: sym(h, "nrt_tensor_get_device_allocation_info")?,
                set_alloc: sym(h, "nrt_allocate_tensor_set")?,
                set_destroy: sym(h, "nrt_destroy_tensor_set")?,
                set_add: sym(h, "nrt_add_tensor_to_tensor_set")?,
                execute: sym(h, "nrt_execute")?,
            })
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Runtime
// ---------------------------------------------------------------------------------------------
/// One initialised runtime. Declare it first in `main` so every tensor/model (which borrow it)
/// is dropped before `nrt_close` runs.
pub struct Runtime {
    api: Api,
}

// libnrt calls on *distinct* tensors/models are safe from multiple threads; the multi-core
// examples rely on that.
unsafe impl Sync for Runtime {}
unsafe impl Send for Runtime {}

impl Runtime {
    pub fn new() -> Result<Self, String> {
        let api = Api::open()?;
        let e = CString::new("").unwrap();
        let rc = unsafe { (api.init)(FRAMEWORK_NO_FW, e.as_ptr(), e.as_ptr()) };
        if rc != 0 {
            return Err(format!(
                "nrt_init rc={rc}. Another process may own the NeuronCores, or \
                 NEURON_LOGICAL_NC_CONFIG does not match what this example needs."
            ));
        }
        Ok(Self { api })
    }

    pub fn status(&self, rc: i32) -> String {
        let p = unsafe { (self.api.status_str)(rc) };
        if p.is_null() {
            return format!("rc={rc}");
        }
        format!("rc={rc} {}", unsafe { CStr::from_ptr(p) }.to_string_lossy())
    }

    pub fn version(&self) -> String {
        let mut v: nrt_version_t = unsafe { std::mem::zeroed() };
        let rc = unsafe { (self.api.get_version)(&mut v, std::mem::size_of::<nrt_version_t>()) };
        if rc != 0 {
            return "unknown".into();
        }
        format!("{}.{}.{}.{}", v.rt_major, v.rt_minor, v.rt_patch, v.rt_maintenance)
    }

    pub fn visible_vncs(&self) -> u32 {
        let mut n = 0u32;
        unsafe { (self.api.visible_vnc_count)(&mut n) };
        n
    }

    /// Device placement of every visible logical core, learned from a probe allocation.
    pub fn bank_map(&self) -> Result<Vec<Placement>, String> {
        let mut out = Vec::new();
        for v in 0..self.visible_vncs() as i32 {
            let t = Tensor::alloc(self, &format!("probe{v}"), 4096, v)?;
            out.push(t.placement()?);
        }
        Ok(out)
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe { (self.api.close)() };
    }
}

/// Where a device tensor physically lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub hbm: i32,
    /// trn2: bit 47 of the device physical address selects the die (two HBM banks per die).
    pub die: u8,
    pub pa: u64,
}

// ---------------------------------------------------------------------------------------------
// Tensors and tensor sets
// ---------------------------------------------------------------------------------------------
pub struct Tensor<'rt> {
    rt: &'rt Runtime,
    pub h: *mut nrt_tensor_t,
    pub size: usize,
}
unsafe impl Send for Tensor<'_> {}
unsafe impl Sync for Tensor<'_> {}

impl<'rt> Tensor<'rt> {
    /// Allocate `size` bytes of HBM in the bank that backs logical core `vnc`.
    pub fn alloc(rt: &'rt Runtime, name: &str, size: usize, vnc: i32) -> Result<Self, String> {
        let c = CString::new(name).unwrap();
        let mut h = std::ptr::null_mut();
        let rc = unsafe { (rt.api.t_alloc)(PLACEMENT_DEVICE, vnc, size, c.as_ptr(), &mut h) };
        if rc != 0 {
            return Err(format!("nrt_tensor_allocate({name}, {size} B, vnc {vnc}): {}", rt.status(rc)));
        }
        Ok(Self { rt, h, size })
    }

    pub fn write(&self, data: &[u8]) -> Result<(), String> {
        let rc = unsafe { (self.rt.api.t_write)(self.h, data.as_ptr() as *const c_void, 0, data.len()) };
        if rc != 0 {
            return Err(format!("nrt_tensor_write: {}", self.rt.status(rc)));
        }
        Ok(())
    }

    pub fn read(&self) -> Result<Vec<u8>, String> {
        let mut b = vec![0u8; self.size];
        let rc = unsafe { (self.rt.api.t_read)(self.h, b.as_mut_ptr() as *mut c_void, 0, self.size) };
        if rc != 0 {
            return Err(format!("nrt_tensor_read: {}", self.rt.status(rc)));
        }
        Ok(b)
    }

    /// Device-to-device copy with the supported API. On SDK 2.34 (runtime 2.36) this works
    /// between ANY two HBM banks of one device, including across dies.
    pub fn copy_from(&self, src: &Tensor) -> Result<(), String> {
        let n = self.size.min(src.size);
        let rc = unsafe { (self.rt.api.t_copy)(src.h, 0, self.h, 0, n) };
        if rc != 0 {
            return Err(format!("nrt_tensor_copy: {}", self.rt.status(rc)));
        }
        Ok(())
    }

    pub fn placement(&self) -> Result<Placement, String> {
        let mut i = nrt_tensor_device_allocation_info_t::default();
        let rc = unsafe { (self.rt.api.t_alloc_info)(self.h, &mut i) };
        if rc != 0 {
            return Err(format!("nrt_tensor_get_device_allocation_info: {}", self.rt.status(rc)));
        }
        Ok(Placement { hbm: i.hbm_index, die: ((i.physical_address >> 47) & 1) as u8, pa: i.physical_address })
    }
}

impl Drop for Tensor<'_> {
    fn drop(&mut self) {
        unsafe { (self.rt.api.t_free)(&mut self.h) };
    }
}

pub struct TensorSet<'rt> {
    rt: &'rt Runtime,
    h: *mut nrt_tensor_set_t,
}
unsafe impl Send for TensorSet<'_> {}
unsafe impl Sync for TensorSet<'_> {}

impl<'rt> TensorSet<'rt> {
    pub fn new(rt: &'rt Runtime) -> Result<Self, String> {
        let mut h = std::ptr::null_mut();
        let rc = unsafe { (rt.api.set_alloc)(&mut h) };
        if rc != 0 {
            return Err(format!("nrt_allocate_tensor_set: {}", rt.status(rc)));
        }
        Ok(Self { rt, h })
    }

    pub fn add(&mut self, name: &str, t: &Tensor) -> Result<(), String> {
        let c = CString::new(name).unwrap();
        let rc = unsafe { (self.rt.api.set_add)(self.h, c.as_ptr(), t.h) };
        if rc != 0 {
            return Err(format!("nrt_add_tensor_to_tensor_set({name}): {}", self.rt.status(rc)));
        }
        Ok(())
    }
}

impl Drop for TensorSet<'_> {
    fn drop(&mut self) {
        unsafe { (self.rt.api.set_destroy)(&mut self.h) };
    }
}

// ---------------------------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct IoTensor {
    pub name: String,
    pub size: usize,
    /// shape[0]; for a `[k, n]` weight this is the contraction dim.
    pub k: u32,
}

pub struct Model<'rt> {
    rt: &'rt Runtime,
    h: *mut nrt_model_t,
    pub vnc: i32,
    /// Inputs in SIGNATURE order (`input0`, `input1`, ...). `make_neff.py` puts the activation
    /// at position 0 and one weight per layer after it.
    pub inputs: Vec<IoTensor>,
    pub outputs: Vec<IoTensor>,
}
unsafe impl Send for Model<'_> {}
unsafe impl Sync for Model<'_> {}

impl<'rt> Model<'rt> {
    pub fn load(rt: &'rt Runtime, neff: &[u8], vnc: i32) -> Result<Self, String> {
        let mut h = std::ptr::null_mut();
        let rc = unsafe { (rt.api.load)(neff.as_ptr() as *const c_void, neff.len(), vnc, 1, &mut h) };
        if rc != 0 {
            return Err(format!("nrt_load on vnc {vnc}: {}", rt.status(rc)));
        }
        let mut m = Self { rt, h, vnc, inputs: vec![], outputs: vec![] };
        m.query_io()?;
        Ok(m)
    }

    fn query_io(&mut self) -> Result<(), String> {
        let mut arr = std::ptr::null_mut();
        let rc = unsafe { (self.rt.api.tensor_info)(self.h, &mut arr) };
        if rc != 0 {
            return Err(format!("nrt_get_model_tensor_info: {}", self.rt.status(rc)));
        }
        let n = unsafe { (*arr).tensor_count } as usize;
        let base = unsafe { (arr as *const u8).add(std::mem::size_of::<nrt_tensor_info_array_t>()) }
            as *const nrt_tensor_info_t;
        let mut ins: Vec<(u32, IoTensor)> = Vec::new();
        for i in 0..n {
            let ti = unsafe { &*base.add(i) };
            let name = unsafe { CStr::from_ptr(ti.name.as_ptr()) }.to_string_lossy().into_owned();
            let k = if !ti.shape.is_null() && ti.ndim > 0 { unsafe { *ti.shape } } else { 1 };
            let io = IoTensor { name: name.clone(), size: ti.size, k };
            match ti.usage {
                USAGE_INPUT => {
                    // `inputK`: K is the signature position. Parse it; never sort names
                    // lexicographically (input10 < input2).
                    let pos = name
                        .strip_prefix("input")
                        .and_then(|s| s.parse::<u32>().ok())
                        .ok_or_else(|| format!("unexpected input name {name:?}; expected inputK"))?;
                    ins.push((pos, io));
                }
                USAGE_OUTPUT => self.outputs.push(io),
                _ => {}
            }
        }
        unsafe { (self.rt.api.free_tensor_info)(arr) };
        ins.sort_by_key(|(p, _)| *p);
        let pos: BTreeSet<u32> = ins.iter().map(|(p, _)| *p).collect();
        if pos.len() != ins.len() || ins.iter().enumerate().any(|(i, (p, _))| *p as usize != i) {
            return Err("input positions are not 0..N without gaps; refusing to bind".into());
        }
        self.inputs = ins.into_iter().map(|(_, t)| t).collect();
        Ok(())
    }

    /// Weight inputs (every input except the activation at position 0).
    pub fn weights(&self) -> &[IoTensor] {
        &self.inputs[1..]
    }

    pub fn weight_bytes(&self) -> usize {
        self.weights().iter().map(|t| t.size).sum()
    }

    /// Execute with `inputs[i]` bound to `self.inputs[i]` and the single output written to `out`.
    pub fn execute(&self, inputs: &[&Tensor], out: &Tensor) -> Result<(), String> {
        let mut is = TensorSet::new(self.rt)?;
        for (io, t) in self.inputs.iter().zip(inputs) {
            is.add(&io.name, t)?;
        }
        let mut os = TensorSet::new(self.rt)?;
        os.add(&self.outputs[0].name, out)?;
        self.execute_sets(&is, &mut os)
    }

    pub fn execute_sets(&self, is: &TensorSet, os: &mut TensorSet) -> Result<(), String> {
        let rc = unsafe { (self.rt.api.execute)(self.h, is.h, os.h) };
        if rc != 0 {
            return Err(format!("nrt_execute on vnc {}: {}", self.vnc, self.rt.status(rc)));
        }
        Ok(())
    }

    /// Build a tensor set binding `inputs` in signature order.
    pub fn input_set(&self, inputs: &[&Tensor]) -> Result<TensorSet<'rt>, String> {
        let mut is = TensorSet::new(self.rt)?;
        for (io, t) in self.inputs.iter().zip(inputs) {
            is.add(&io.name, t)?;
        }
        Ok(is)
    }

    pub fn output_set(&self, out: &Tensor) -> Result<TensorSet<'rt>, String> {
        let mut os = TensorSet::new(self.rt)?;
        os.add(&self.outputs[0].name, out)?;
        Ok(os)
    }
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        unsafe { (self.rt.api.unload)(self.h) };
    }
}

// ---------------------------------------------------------------------------------------------
// Deterministic data
// ---------------------------------------------------------------------------------------------
/// bf16 values with random sign and mantissa and a fixed exponent near `1/sqrt(k)`, so a chain
/// of `[*, k] x [k, n]` matmuls neither underflows to zero nor overflows. A degenerate output
/// (all zero / all NaN) would make every bit-exact comparison pass, so this matters.
pub fn bf16_data(seed: u64, bytes: usize, k: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let exp = (127.0 - 0.5 * (k.max(1) as f64).log2() - 0.25).round().clamp(1.0, 250.0) as u16;
    let mut out = vec![0u8; bytes];
    for pair in out.chunks_mut(2) {
        let r = next();
        let bits = (((r & 1) as u16) << 15) | (exp << 7) | ((r >> 1) as u16 & 0x7f);
        pair[0] = bits as u8;
        if pair.len() > 1 {
            pair[1] = (bits >> 8) as u8;
        }
    }
    out
}

/// Weight data for (model member `member`, input position `pos`).
pub fn weight_data(member: u64, pos: usize, io: &IoTensor) -> Vec<u8> {
    bf16_data(member.wrapping_mul(1_000_003) ^ (pos as u64).wrapping_mul(0x1000_0001), io.size, io.k)
}

/// Rejects outputs that would make a bit-exact comparison meaningless.
pub fn check_nondegenerate(out: &[u8]) -> Result<(), String> {
    if out.iter().all(|&b| b == 0) {
        return Err("output is all zero; comparison would be vacuous".into());
    }
    let first = &out[..2];
    if out.chunks(2).all(|c| c == first) {
        return Err("output is a single repeated value; comparison would be vacuous".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------
pub fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

pub fn flag(name: &str) -> bool {
    std::env::args().any(|x| x == name)
}

pub fn read_neff(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| {
        eprintln!("cannot read NEFF {path}: {e}\nbuild one with: python3 scripts/make_neff.py --help");
        std::process::exit(2)
    })
}

pub fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

pub fn gbps(bytes: usize, d: Duration) -> f64 {
    bytes as f64 / d.as_secs_f64() / 1e9
}

pub fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    v[v.len() / 2]
}

pub fn time<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed())
}

pub fn die_exit(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}

pub fn print_header(rt: &Runtime) {
    println!("libnrt {} | visible logical cores: {} | NEURON_LOGICAL_NC_CONFIG={}",
        rt.version(), rt.visible_vncs(),
        std::env::var("NEURON_LOGICAL_NC_CONFIG").unwrap_or_else(|_| "unset (trn2 default 2)".into()));
}
