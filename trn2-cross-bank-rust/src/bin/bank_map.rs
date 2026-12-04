//! Print which HBM bank and die backs every visible logical core.
//!
//! The vnc -> bank mapping is a permutation, not identity, and it changes with LNC. Always derive
//! "same bank" / "same die" from the tensor's physical address, never from the core index.
use trn2_cross_bank::*;

fn main() {
    let rt = Runtime::new().unwrap_or_else(|e| die_exit(e));
    print_header(&rt);
    let map = rt.bank_map().unwrap_or_else(|e| die_exit(e));
    println!("{:>4}  {:>5}  {:>4}  physical address", "vnc", "bank", "die");
    for (v, p) in map.iter().enumerate() {
        println!("{v:>4}  hbm{:<2}  die{}  0x{:012x}", p.hbm, p.die, p.pa);
    }
}
