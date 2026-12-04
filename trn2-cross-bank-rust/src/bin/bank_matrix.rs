//! `nrt_tensor_copy` between every ordered pair of HBM banks, byte-exact, with bandwidth.
//!
//! Up to runtime 2.35 (SDK 2.33) `nrt_tensor_copy` refused any copy whose source and destination
//! were in different banks ("Tensors must be allocated on same HBM"). From runtime 2.36 (SDK 2.34)
//! the check is per *device*, so all 16 pairs on a trn2 device work, including cross-die.
//!
//!   bank_matrix [--mib N] [--reps N]
use trn2_cross_bank::*;

fn main() {
    let mib: usize = arg("--mib", 64);
    let reps: usize = arg("--reps", 5);
    let size = mib << 20;

    let rt = Runtime::new().unwrap_or_else(|e| die_exit(e));
    print_header(&rt);
    let map = rt.bank_map().unwrap_or_else(|e| die_exit(e));
    // One representative core per bank.
    let mut banks: Vec<(i32, i32, u8)> = Vec::new(); // (hbm, vnc, die)
    for (v, p) in map.iter().enumerate() {
        if !banks.iter().any(|b| b.0 == p.hbm) {
            banks.push((p.hbm, v as i32, p.die));
        }
    }
    banks.sort();
    println!("{} banks; copy size {mib} MiB, median of {reps}\n", banks.len());
    println!("{:<14} {:<16} {:>9} {:>9}  readback", "pair", "relationship", "ms", "GB/s");

    let mut ok = 0;
    let mut fail = 0;
    for &(sh, sv, sd) in &banks {
        for &(dh, dv, dd) in &banks {
            let rel = if sh == dh { "same bank" } else if sd == dd { "cross-bank" } else { "cross-DIE" };
            let src = Tensor::alloc(&rt, "src", size, sv).unwrap_or_else(|e| die_exit(e));
            let dst = Tensor::alloc(&rt, "dst", size, dv).unwrap_or_else(|e| die_exit(e));
            // Confirm the banks from the physical address, not from the core index.
            let (ps, pd) = (src.placement().unwrap(), dst.placement().unwrap());
            assert_eq!((ps.hbm, pd.hbm), (sh, dh), "allocation landed in an unexpected bank");
            let pat = bf16_data((sh * 8 + dh) as u64, size, 512);
            src.write(&pat).unwrap_or_else(|e| die_exit(e));
            dst.write(&vec![0u8; size]).unwrap_or_else(|e| die_exit(e));

            let mut times = Vec::new();
            let mut err = None;
            for _ in 0..reps {
                let (r, d) = time(|| dst.copy_from(&src));
                if let Err(e) = r {
                    err = Some(e);
                    break;
                }
                times.push(d);
            }
            let label = format!("hbm{sh} -> hbm{dh}");
            match err {
                Some(e) => {
                    fail += 1;
                    println!("{label:<14} {rel:<16} {:>9} {:>9}  REFUSED: {e}", "-", "-");
                }
                None => {
                    let good = dst.read().map(|b| b == pat).unwrap_or(false);
                    let t = median(times);
                    if good { ok += 1 } else { fail += 1 }
                    println!("{label:<14} {rel:<16} {:>9.3} {:>9.2}  {}", ms(t), gbps(size, t),
                        if good { "MATCH" } else { "MISMATCH" });
                }
            }
        }
    }
    let n = banks.len() * banks.len();
    println!("\n{ok}/{n} pairs copied and verified byte-exact");
    if fail > 0 {
        println!("FAIL: {fail} pair(s) refused or mismatched. Runtimes before 2.36 (SDK 2.34) refuse cross-bank copies.");
        std::process::exit(1);
    }
    println!("PASS");
}
