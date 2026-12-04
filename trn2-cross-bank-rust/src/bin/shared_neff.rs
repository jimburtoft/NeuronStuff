//! One loaded NEFF serving many models that share an architecture but have different weights.
//!
//! The NEFF is loaded once. Each member's weights are resident in HBM with its own pre-built
//! tensor set, so switching models is choosing a different tensor set: no `nrt_load`, no
//! host-to-device transfer. Compared against reloading the NEFF and rewriting the weights from
//! host memory for each request. This needs no cross-bank support; it is the base pattern the
//! cross-bank examples build on.
//!
//!   shared_neff --neff F [--members N] [--requests N] [--vnc N]
use trn2_cross_bank::*;

fn main() {
    let neff = read_neff(&arg::<String>("--neff", String::new()));
    let members: usize = arg("--members", 8);
    let requests: usize = arg("--requests", 200);
    let vnc: i32 = arg("--vnc", 0);

    let rt = Runtime::new().unwrap_or_else(|e| die_exit(e));
    print_header(&rt);
    let (model, t_load) = time(|| Model::load(&rt, &neff, vnc));
    let model = model.unwrap_or_else(|e| die_exit(e));
    let ins = model.inputs.clone();
    println!("NEFF loaded on vnc {vnc} in {:.2} ms: {} weight tensors, {:.1} MiB per member, {members} members",
        ms(t_load), ins.len() - 1, model.weight_bytes() as f64 / 1048576.0);

    // Host copies of every member's weights (a server would read these from disk).
    let host: Vec<Vec<Vec<u8>>> = (0..members)
        .map(|m| (1..ins.len()).map(|p| weight_data(m as u64, p, &ins[p])).collect())
        .collect();
    let act = Tensor::alloc(&rt, "x", ins[0].size, vnc).unwrap();
    act.write(&bf16_data(7, ins[0].size, 1)).unwrap();
    let out = Tensor::alloc(&rt, "out", model.outputs[0].size, vnc).unwrap();

    // Resident: every member's weights in HBM, one tensor set each.
    let (dev, t_fill) = time(|| {
        (0..members)
            .map(|m| {
                (1..ins.len())
                    .map(|p| {
                        let t = Tensor::alloc(&rt, &format!("m{m}w{p}"), ins[p].size, vnc).unwrap();
                        t.write(&host[m][p - 1]).unwrap();
                        t
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    });
    let sets: Vec<TensorSet> = dev
        .iter()
        .map(|w| {
            let mut v: Vec<&Tensor> = vec![&act];
            v.extend(w.iter());
            model.input_set(&v).unwrap()
        })
        .collect();
    let mut os = model.output_set(&out).unwrap();
    println!("startup: wrote {members} members to HBM in {:.1} ms ({:.2} GB/s)",
        ms(t_fill), gbps(members * model.weight_bytes(), t_fill));

    // References, and proof the members are distinguishable (otherwise a wrong switch would pass).
    let mut refs = Vec::new();
    for s in &sets {
        model.execute_sets(s, &mut os).unwrap();
        let r = out.read().unwrap();
        check_nondegenerate(&r).unwrap_or_else(|e| die_exit(e));
        refs.push(r);
    }
    for i in 0..members {
        for j in 0..i {
            if refs[i] == refs[j] {
                die_exit(format!("members {i} and {j} give identical output; verification would be vacuous"));
            }
        }
    }

    let mut seq = 12345u64;
    let mut stream = || {
        seq = seq.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seq >> 33) as usize % members
    };
    let stream: Vec<usize> = (0..requests).map(|_| stream()).collect();

    // Policy 1: resident switch.
    let mut t_res = Vec::new();
    for &m in &stream {
        let (_, d) = time(|| model.execute_sets(&sets[m], &mut os).unwrap());
        t_res.push(d);
        if out.read().unwrap() != refs[m] {
            die_exit(format!("resident: wrong output for member {m}"));
        }
    }

    // Policy 2: reload the NEFF and rewrite the weights from host per request.
    let mut t_rel = Vec::new();
    for &m in &stream[..requests.min(50)] {
        let (r, d) = time(|| {
            let mdl = Model::load(&rt, &neff, vnc)?;
            let w: Vec<Tensor> = (1..ins.len())
                .map(|p| {
                    let t = Tensor::alloc(&rt, &format!("r{p}"), ins[p].size, vnc).unwrap();
                    t.write(&host[m][p - 1]).unwrap();
                    t
                })
                .collect();
            let mut v: Vec<&Tensor> = vec![&act];
            v.extend(w.iter());
            mdl.execute(&v, &out)
        });
        r.unwrap_or_else(|e| die_exit(e));
        t_rel.push(d);
        if out.read().unwrap() != refs[m] {
            die_exit(format!("reload: wrong output for member {m}"));
        }
    }

    let (nres, nrel) = (t_res.len(), t_rel.len());
    let (a, b) = (median(t_res), median(t_rel));
    println!("\nper request (switch model + execute), median:");
    println!("  resident tensor-set switch : {:>9.3} ms   ({} requests, all verified)", ms(a), nres);
    println!("  reload NEFF + host write   : {:>9.3} ms   ({} requests, all verified)", ms(b), nrel);
    println!("  speedup                    : {:>9.1}x", ms(b) / ms(a));
    println!("HBM cost of resident: {members} x {:.1} MiB", model.weight_bytes() as f64 / 1048576.0);
    println!("PASS");
}
