//! Write a model to ONE HBM bank from the host, then replicate it to every other bank with
//! device-to-device `nrt_tensor_copy`, and run it on every core with bit-identical output.
//!
//! The host writes the weights once. The other banks are filled over the device fabric, which is
//! faster than PCIe and does not touch host memory. Then all cores execute concurrently, each from
//! the copy in its own bank.
//!
//!   replicate --neff F [--iters N]
use std::sync::Barrier;
use trn2_cross_bank::*;

fn main() {
    let neff = read_neff(&arg::<String>("--neff", String::new()));
    let iters: usize = arg("--iters", 200);

    let rt = Runtime::new().unwrap_or_else(|e| die_exit(e));
    print_header(&rt);
    let map = rt.bank_map().unwrap_or_else(|e| die_exit(e));
    let n = map.len();
    for (v, p) in map.iter().enumerate() {
        println!("  vnc {v}: hbm{} die{}", p.hbm, p.die);
    }

    let models: Vec<Model> = (0..n as i32).map(|v| Model::load(&rt, &neff, v).unwrap_or_else(|e| die_exit(e))).collect();
    let ins = models[0].inputs.clone();
    let wbytes = models[0].weight_bytes();

    // Weights for vnc 0 from host. Host buffers are built BEFORE the timer, so the number is
    // the host->HBM transfer only, not weight generation.
    let host: Vec<Vec<u8>> = (1..ins.len()).map(|p| weight_data(1, p, &ins[p])).collect();
    let src: Vec<Tensor> = (1..ins.len())
        .map(|p| Tensor::alloc(&rt, &format!("w{p}@0"), ins[p].size, 0).unwrap())
        .collect();
    let (_, t_host) = time(|| {
        for (t, h) in src.iter().zip(&host) {
            t.write(h).unwrap();
        }
    });
    println!("\nhost -> hbm{}: {:.1} MiB in {:.3} ms = {:.2} GB/s (reference: PCIe path)",
        map[0].hbm, wbytes as f64 / 1048576.0, ms(t_host), gbps(wbytes, t_host));

    // Replicate to every other bank, device to device. Destinations are poisoned first so a
    // copy that silently did nothing cannot pass the check.
    let mut copies: Vec<Vec<Tensor>> = Vec::new();
    for v in 1..n as i32 {
        let dst: Vec<Tensor> = (1..ins.len())
            .map(|p| {
                let t = Tensor::alloc(&rt, &format!("w{p}@{v}"), ins[p].size, v).unwrap();
                t.write(&vec![0xA5u8; ins[p].size]).unwrap();
                t
            })
            .collect();
        copies.push(dst);
    }
    let (r, t_rep) = time(|| -> Result<(), String> {
        for dst in &copies {
            for (d, s) in dst.iter().zip(&src) {
                d.copy_from(s)?;
            }
        }
        Ok(())
    });
    r.unwrap_or_else(|e| die_exit(format!("{e}\n(runtimes before 2.36 / SDK 2.34 refuse cross-bank copies)")));
    let moved = wbytes * (n - 1);
    println!("replicated hbm{} -> {} other banks: {:.1} MiB in {:.3} ms = {:.2} GB/s (device to device)",
        map[0].hbm, n - 1, moved as f64 / 1048576.0, ms(t_rep), gbps(moved, t_rep));
    for (i, dst) in copies.iter().enumerate() {
        let p = dst[0].placement().unwrap();
        assert_eq!(p.hbm, map[i + 1].hbm);
    }
    copies.insert(0, src);

    // Run on every core from its local copy; outputs must be bit-identical.
    let acts: Vec<Tensor> = (0..n as i32)
        .map(|v| {
            let t = Tensor::alloc(&rt, "x", ins[0].size, v).unwrap();
            t.write(&bf16_data(7, ins[0].size, 1)).unwrap();
            t
        })
        .collect();
    let outs: Vec<Tensor> = (0..n as i32).map(|v| Tensor::alloc(&rt, "out", models[0].outputs[0].size, v).unwrap()).collect();
    let mut results = Vec::new();
    for v in 0..n {
        let mut b: Vec<&Tensor> = vec![&acts[v]];
        b.extend(copies[v].iter());
        models[v].execute(&b, &outs[v]).unwrap_or_else(|e| die_exit(e));
        results.push(outs[v].read().unwrap());
    }
    check_nondegenerate(&results[0]).unwrap_or_else(|e| die_exit(e));
    let same = results.iter().all(|r| *r == results[0]);
    println!("\n{n} cores, {n} banks, one model: outputs bit-identical = {same}");
    if !same {
        die_exit("outputs differ between banks");
    }

    // Concurrent: every core executing from its own bank at once.
    let barrier = Barrier::new(n);
    let rates: Vec<f64> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n)
            .map(|v| {
                let (m, c, a, o, bar) = (&models[v], &copies[v], &acts[v], &outs[v], &barrier);
                s.spawn(move || {
                    let mut b: Vec<&Tensor> = vec![a];
                    b.extend(c.iter());
                    let is = m.input_set(&b).unwrap();
                    let mut os = m.output_set(o).unwrap();
                    bar.wait();
                    let (_, d) = time(|| {
                        for _ in 0..iters {
                            m.execute_sets(&is, &mut os).unwrap();
                        }
                    });
                    iters as f64 / d.as_secs_f64()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (v, r) in rates.iter().enumerate() {
        println!("  vnc {v} (hbm{}): {r:>8.0} executes/s", map[v].hbm);
    }
    println!("  aggregate: {:.0} executes/s", rates.iter().sum::<f64>());
    let again = (0..n).all(|v| outs[v].read().unwrap() == results[0]);
    println!("re-verified after concurrent run: {again}");
    if !again {
        die_exit("outputs changed during concurrent run");
    }
    println!("PASS");
}
