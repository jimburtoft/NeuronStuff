//! Store a model ONCE across the whole device (a quarter of its bytes in each HBM bank), then
//! gather it into one bank on demand and run it.
//!
//! Striping lets a device hold ~4x more distinct models than keeping a full copy per bank, at the
//! cost of a gather before first use. Tensors are assigned to banks largest-first into the
//! emptiest bank, so each bank holds ~25% of the BYTES (round-robin by tensor index is badly
//! unbalanced when tensor sizes are skewed). The gathered model must produce output
//! bit-identical to the same weights written directly into the destination bank.
//!
//!   striped_gather --neff F [--vnc N] [--reps N]
use trn2_cross_bank::*;

fn main() {
    let neff = read_neff(&arg::<String>("--neff", String::new()));
    let vnc: i32 = arg("--vnc", 0);
    let reps: usize = arg("--reps", 5);

    let rt = Runtime::new().unwrap_or_else(|e| die_exit(e));
    print_header(&rt);
    let map = rt.bank_map().unwrap_or_else(|e| die_exit(e));
    // One owner core per bank.
    let mut owners: Vec<i32> = Vec::new();
    for (v, p) in map.iter().enumerate() {
        if !owners.iter().any(|&o| map[o as usize].hbm == p.hbm) {
            owners.push(v as i32);
        }
    }
    let model = Model::load(&rt, &neff, vnc).unwrap_or_else(|e| die_exit(e));
    let ins = model.inputs.clone();
    let wbytes = model.weight_bytes();

    // Largest-first into the emptiest bank.
    let mut order: Vec<usize> = (1..ins.len()).collect();
    order.sort_by_key(|&p| std::cmp::Reverse(ins[p].size));
    let mut load = vec![0usize; owners.len()];
    let mut home = vec![0usize; ins.len()];
    for p in order {
        let b = (0..owners.len()).min_by_key(|&b| load[b]).unwrap();
        home[p] = b;
        load[b] += ins[p].size;
    }
    println!("\nstriped archive: {:.1} MiB in {} tensors across {} banks", wbytes as f64 / 1048576.0, ins.len() - 1, owners.len());
    for (b, &o) in owners.iter().enumerate() {
        let rel = if map[o as usize].hbm == map[vnc as usize].hbm { "local" }
            else if map[o as usize].die == map[vnc as usize].die { "same die" } else { "other die" };
        println!("  hbm{} ({rel:<9}): {:>7.1} MiB  {:>5.1}%", map[o as usize].hbm,
            load[b] as f64 / 1048576.0, 100.0 * load[b] as f64 / wbytes as f64);
    }
    let archive: Vec<Option<Tensor>> = (0..ins.len())
        .map(|p| {
            if p == 0 {
                return None;
            }
            let t = Tensor::alloc(&rt, &format!("a{p}"), ins[p].size, owners[home[p]]).unwrap();
            t.write(&weight_data(3, p, &ins[p])).unwrap();
            Some(t)
        })
        .collect();

    // Reference: the same weights written straight into the destination bank.
    let act = Tensor::alloc(&rt, "x", ins[0].size, vnc).unwrap();
    act.write(&bf16_data(7, ins[0].size, 1)).unwrap();
    let out = Tensor::alloc(&rt, "out", model.outputs[0].size, vnc).unwrap();
    let reference = {
        let w: Vec<Tensor> = (1..ins.len())
            .map(|p| {
                let t = Tensor::alloc(&rt, &format!("r{p}"), ins[p].size, vnc).unwrap();
                t.write(&weight_data(3, p, &ins[p])).unwrap();
                t
            })
            .collect();
        let mut b: Vec<&Tensor> = vec![&act];
        b.extend(w.iter());
        model.execute(&b, &out).unwrap_or_else(|e| die_exit(e));
        out.read().unwrap()
    };
    check_nondegenerate(&reference).unwrap_or_else(|e| die_exit(e));

    // Landing zone in the destination bank, poisoned so a no-op gather cannot pass.
    let land: Vec<Tensor> = (1..ins.len())
        .map(|p| Tensor::alloc(&rt, &format!("l{p}"), ins[p].size, vnc).unwrap())
        .collect();
    let mut times = Vec::new();
    for _ in 0..reps {
        for t in &land {
            t.write(&vec![0xA5u8; t.size]).unwrap();
        }
        let (r, d) = time(|| -> Result<(), String> {
            for p in 1..ins.len() {
                land[p - 1].copy_from(archive[p].as_ref().unwrap())?;
            }
            Ok(())
        });
        r.unwrap_or_else(|e| die_exit(format!("{e}\n(runtimes before 2.36 / SDK 2.34 refuse cross-bank copies)")));
        times.push(d);
    }
    let t = median(times);
    let remote: usize = (1..ins.len()).filter(|&p| map[owners[home[p]] as usize].hbm != map[vnc as usize].hbm).map(|p| ins[p].size).sum();
    println!("\ngather into hbm{} (vnc {vnc}): {:.1} MiB in {:.3} ms = {:.2} GB/s  ({:.1} MiB crossed banks; median of {reps})",
        map[vnc as usize].hbm, wbytes as f64 / 1048576.0, ms(t), gbps(wbytes, t), remote as f64 / 1048576.0);

    let mut b: Vec<&Tensor> = vec![&act];
    b.extend(land.iter());
    out.write(&vec![0u8; out.size]).unwrap();
    model.execute(&b, &out).unwrap_or_else(|e| die_exit(e));
    let same = out.read().unwrap() == reference;
    println!("gathered model output == directly written model output: {}", if same { "IDENTICAL" } else { "DIFFERENT" });
    println!("HBM per model: striped {:.1} MiB vs {:.1} MiB for a copy in every bank",
        wbytes as f64 / 1048576.0, (wbytes * owners.len()) as f64 / 1048576.0);
    if !same {
        die_exit("gathered output differs");
    }
    println!("PASS");
}
