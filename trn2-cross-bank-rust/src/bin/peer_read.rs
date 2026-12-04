//! Run a model on one core while its weights stay in a DIFFERENT HBM bank (no copy).
//!
//! Runtime 2.36 (SDK 2.34) lets a NEFF input live in any bank its core's DMA engines can reach.
//! On trn2 that is the core's own bank and the other bank on the same die. A bank on the other
//! die is refused cleanly at execute (`NRT_INVALID`, "DMA engines cannot reach that HBM"),
//! before any DMA is issued. To use another die's weights, copy them first (see `replicate`).
//!
//! For each bank this binds the weights there and executes on `--vnc`, compares output
//! bit-for-bit with the all-local run, and reports the per-execute cost of reading remotely.
//!
//!   peer_read --neff F [--vnc N] [--reps N]
use trn2_cross_bank::*;

fn main() {
    let neff = read_neff(&arg::<String>("--neff", String::new()));
    let vnc: i32 = arg("--vnc", 0);
    let reps: usize = arg("--reps", 200);

    let rt = Runtime::new().unwrap_or_else(|e| die_exit(e));
    print_header(&rt);
    let map = rt.bank_map().unwrap_or_else(|e| die_exit(e));
    let me = map[vnc as usize];
    let model = Model::load(&rt, &neff, vnc).unwrap_or_else(|e| die_exit(e));
    let ins = model.inputs.clone();
    println!("model on vnc {vnc} (hbm{} die{}); {:.1} MiB of weights in {} tensors\n",
        me.hbm, me.die, model.weight_bytes() as f64 / 1048576.0, ins.len() - 1);

    let act = Tensor::alloc(&rt, "x", ins[0].size, vnc).unwrap();
    act.write(&bf16_data(7, ins[0].size, 1)).unwrap();
    let out = Tensor::alloc(&rt, "out", model.outputs[0].size, vnc).unwrap();

    let mut owners: Vec<i32> = Vec::new();
    for (v, p) in map.iter().enumerate() {
        if p.hbm == me.hbm && v as i32 != vnc {
            continue;
        }
        if !owners.iter().any(|&o| map[o as usize].hbm == p.hbm) {
            owners.push(v as i32);
        }
    }
    // Local bank first: it is the reference.
    owners.sort_by_key(|&o| map[o as usize].hbm != me.hbm);

    println!("{:<6} {:<10} {:>10} {:>9}  output", "bank", "relation", "exec ms", "vs local");
    let mut reference: Option<Vec<u8>> = None;
    let mut local_ms = 0.0;
    let mut n_ok = 0;
    let mut n_refused_xdie = 0;
    let mut unexpected = false;
    for &o in &owners {
        let p = map[o as usize];
        let rel = if p.hbm == me.hbm { "local" } else if p.die == me.die { "same die" } else { "other die" };
        let w: Vec<Tensor> = (1..ins.len())
            .map(|q| {
                let t = Tensor::alloc(&rt, &format!("w{q}"), ins[q].size, o).unwrap();
                t.write(&weight_data(5, q, &ins[q])).unwrap();
                t
            })
            .collect();
        assert_eq!(w[0].placement().unwrap().hbm, p.hbm);
        let mut b: Vec<&Tensor> = vec![&act];
        b.extend(w.iter());
        let is = model.input_set(&b).unwrap();
        let mut os = model.output_set(&out).unwrap();
        out.write(&vec![0u8; out.size]).unwrap();
        match model.execute_sets(&is, &mut os) {
            Err(e) => {
                println!("hbm{:<3} {rel:<10} {:>10} {:>9}  REFUSED ({e})", p.hbm, "-", "-");
                if rel == "other die" { n_refused_xdie += 1 } else { unexpected = true }
            }
            Ok(()) => {
                let got = out.read().unwrap();
                let mut times = Vec::with_capacity(reps);
                for _ in 0..reps {
                    times.push(time(|| model.execute_sets(&is, &mut os).unwrap()).1);
                }
                let t = ms(median(times));
                let verdict = match &reference {
                    None => {
                        check_nondegenerate(&got).unwrap_or_else(|e| die_exit(e));
                        reference = Some(got);
                        local_ms = t;
                        "reference".to_string()
                    }
                    Some(r) => {
                        if *r == got { "IDENTICAL".into() } else { unexpected = true; "DIFFERENT".into() }
                    }
                };
                if rel == "other die" { unexpected = true; }
                n_ok += 1;
                println!("hbm{:<3} {rel:<10} {:>10.4} {:>8.3}x  {verdict}", p.hbm, t, t / local_ms);
            }
        }
    }
    println!();
    println!("executed from {n_ok} bank(s); refused cross-die: {n_refused_xdie}");
    if unexpected || n_ok < 2 {
        println!("FAIL: expected local + same-die to run identically and other-die banks to be refused");
        std::process::exit(1);
    }
    println!("PASS");
}
