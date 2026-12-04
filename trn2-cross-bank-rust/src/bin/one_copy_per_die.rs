//! Serve EVERY core on the device from just two copies of the weights: one per die.
//!
//! Combines the two capabilities: one cross-die `nrt_tensor_copy` seeds the second die, then
//! every core binds the copy on its own die, whether that copy is in its own bank or the die-mate
//! bank. The other banks hold no weights at all. Run at LNC=1 for all 8 physical cores of a
//! trn2 device (cores share banks in pairs), or at LNC=2 for 4 logical cores.
//!
//!   NEURON_LOGICAL_NC_CONFIG=1 one_copy_per_die --neff F [--secs N]
use std::sync::Barrier;
use std::time::{Duration, Instant};
use trn2_cross_bank::*;

fn main() {
    let neff = read_neff(&arg::<String>("--neff", String::new()));
    let secs: u64 = arg("--secs", 5);

    let rt = Runtime::new().unwrap_or_else(|e| die_exit(e));
    print_header(&rt);
    let map = rt.bank_map().unwrap_or_else(|e| die_exit(e));
    let n = map.len();
    for (v, p) in map.iter().enumerate() {
        println!("  vnc {v}: hbm{} die{}", p.hbm, p.die);
    }
    // One storing core per die: the first core seen on that die.
    let mut store: Vec<(u8, usize)> = Vec::new();
    for (v, p) in map.iter().enumerate() {
        if !store.iter().any(|s| s.0 == p.die) {
            store.push((p.die, v));
        }
    }
    let models: Vec<Model> = (0..n as i32).map(|v| Model::load(&rt, &neff, v).unwrap_or_else(|e| die_exit(e))).collect();
    let ins = models[0].inputs.clone();
    let wbytes = models[0].weight_bytes();

    // Copy A from host into the first die's storing bank.
    let (da, va) = store[0];
    let copy_a: Vec<Tensor> = (1..ins.len())
        .map(|p| {
            let t = Tensor::alloc(&rt, &format!("A{p}"), ins[p].size, va as i32).unwrap();
            t.write(&weight_data(9, p, &ins[p])).unwrap();
            t
        })
        .collect();
    println!("\ncopy A: host -> hbm{} (die{da}), {:.1} MiB", map[va].hbm, wbytes as f64 / 1048576.0);
    let mut copies: Vec<(u8, Vec<Tensor>)> = vec![(da, copy_a)];
    for &(db, vb) in &store[1..] {
        let dst: Vec<Tensor> = (1..ins.len())
            .map(|p| {
                let t = Tensor::alloc(&rt, &format!("B{p}"), ins[p].size, vb as i32).unwrap();
                t.write(&vec![0xA5u8; ins[p].size]).unwrap();
                t
            })
            .collect();
        let (r, d) = time(|| -> Result<(), String> {
            for (t, s) in dst.iter().zip(&copies[0].1) {
                t.copy_from(s)?;
            }
            Ok(())
        });
        r.unwrap_or_else(|e| die_exit(format!("{e}\n(runtimes before 2.36 / SDK 2.34 refuse cross-bank copies)")));
        println!("copy B: hbm{} -> hbm{} (die{da} -> die{db}) device-to-device in {:.3} ms = {:.2} GB/s",
            map[va].hbm, map[vb].hbm, ms(d), gbps(wbytes, d));
        copies.push((db, dst));
    }

    // Bind every core to its die's copy and verify bit-exactly.
    let acts: Vec<Tensor> = (0..n as i32)
        .map(|v| {
            let t = Tensor::alloc(&rt, "x", ins[0].size, v).unwrap();
            t.write(&bf16_data(7, ins[0].size, 1)).unwrap();
            t
        })
        .collect();
    let outs: Vec<Tensor> = (0..n as i32).map(|v| Tensor::alloc(&rt, "out", models[0].outputs[0].size, v).unwrap()).collect();
    let src_of = |v: usize| copies.iter().position(|c| c.0 == map[v].die).unwrap();
    let mut reference: Option<Vec<u8>> = None;
    println!();
    for v in 0..n {
        let c = &copies[src_of(v)].1;
        let mut b: Vec<&Tensor> = vec![&acts[v]];
        b.extend(c.iter());
        models[v].execute(&b, &outs[v]).unwrap_or_else(|e| die_exit(e));
        let got = outs[v].read().unwrap();
        let wb = c[0].placement().unwrap().hbm;
        let how = if wb == map[v].hbm { "own bank" } else { "die-mate bank" };
        let ok = match &reference {
            None => {
                check_nondegenerate(&got).unwrap_or_else(|e| die_exit(e));
                reference = Some(got);
                true
            }
            Some(r) => *r == got,
        };
        println!("  vnc {v} (hbm{}): weights in hbm{wb} ({how:<13}) -> {}", map[v].hbm, if ok { "bit-identical" } else { "DIFFERENT" });
        if !ok {
            die_exit("output differs");
        }
    }

    // All cores concurrently.
    let barrier = Barrier::new(n);
    let counts: Vec<u64> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n)
            .map(|v| {
                let (m, c, a, o, bar) = (&models[v], &copies[src_of(v)].1, &acts[v], &outs[v], &barrier);
                s.spawn(move || {
                    let mut b: Vec<&Tensor> = vec![a];
                    b.extend(c.iter());
                    let is = m.input_set(&b).unwrap();
                    let mut os = m.output_set(o).unwrap();
                    bar.wait();
                    let end = Instant::now() + Duration::from_secs(secs);
                    let mut k = 0u64;
                    while Instant::now() < end {
                        m.execute_sets(&is, &mut os).unwrap();
                        k += 1;
                    }
                    k
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("\nall {n} cores concurrently for {secs} s:");
    for v in 0..n {
        println!("  vnc {v}: {:>8.0} executes/s", counts[v] as f64 / secs as f64);
    }
    println!("  aggregate: {:.0} executes/s", counts.iter().sum::<u64>() as f64 / secs as f64);
    let r = reference.unwrap();
    let again = outs.iter().all(|o| o.read().unwrap() == r);
    let banks: std::collections::BTreeSet<i32> = map.iter().map(|p| p.hbm).collect();
    let used: std::collections::BTreeSet<i32> = copies.iter().map(|c| c.1[0].placement().unwrap().hbm).collect();
    println!("re-verified after the run: {again}");
    println!("weight copies: {} (banks used {:?}, banks holding no weights {:?})",
        copies.len(), used, banks.difference(&used).collect::<Vec<_>>());
    if !again {
        die_exit("outputs changed during concurrent run");
    }
    println!("PASS");
}
