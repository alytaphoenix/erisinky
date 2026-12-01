//! Does a newcomer's prefill stall the seats that are already decoding?
//!
//! The driver runs one `step` per tick, and a tick that admits a seat runs that seat's prefill before the step. If
//! prefill is long, every live seat waits for the whole of it. This test measures how long a tick takes with and
//! without an arrival, and reports the ratio.
//!
//! It deliberately asserts nothing about the wall clock: timings are printed, and the structural claims (the
//! arrival is admitted, and every running seat keeps emitting afterwards) are what the test checks.
//!
//! ```text
//! INK_MODEL=/path/to/Inkling-2-Mini-Q4_K_M.gguf cargo test --release --test seats_fairness -- --nocapture
//! ```

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use inkling::batch::BatchEngine;
use inkling::engine::Engine;
use inkling::seat_driver::{SeatDriver, SeatEvent, SeatRequest};
use inkling::seats::{RealSeatEngine, Sampling, SeatBackend, NO_STOP};
use inkling::tokenizer::Tokenizer;

const GREEDY: Sampling = Sampling { temp: 1.0, top_k: 1, top_p: 1.0, softcap: 0.0 };
const SEED: u64 = 0x5EED_5EED;
const CTX: usize = 4096;

fn model_path() -> Option<String> {
    match std::env::var("INK_MODEL") {
        Ok(p) if !p.trim().is_empty() => {
            assert!(
                std::path::Path::new(&p).exists(),
                "INK_MODEL points at {p}, which does not exist"
            );
            Some(p)
        }
        _ => None,
    }
}

fn skip_line() -> Option<String> {
    match model_path() {
        Some(p) => Some(p),
        None => {
            const MSG: &[u8] = b"skipped: set INK_MODEL=/path/to/Inkling-2-Mini-Q4_K_M.gguf\n";
            unsafe { libc::write(2, MSG.as_ptr() as *const libc::c_void, MSG.len()) };
            None
        }
    }
}

fn new_engine<'a>(eng: &'a Engine, max_batch: usize, init_swa: usize, init_full: usize) -> BatchEngine<'a> {
    let max_mem = BatchEngine::safe_mem_limit(eng, None);
    BatchEngine::try_new(eng, max_batch, CTX, init_swa, init_full, false, max_mem)
        .unwrap_or_else(|e| panic!("BatchEngine::try_new: {e}"))
}

fn median(mut v: Vec<Duration>) -> Duration {
    v.sort();
    if v.is_empty() {
        return Duration::ZERO;
    }
    v[v.len() / 2]
}


/// Ticks once and files any emitted token under its tag.
fn drain<E: inkling::seats::SeatEngine>(
    driver: &mut SeatDriver<E>,
    emitted: &mut BTreeMap<u64, Vec<u32>>,
) -> Vec<SeatEvent> {
    let events = driver.drain_events();
    for ev in &events {
        if let SeatEvent::Token { tag, tok, .. } = ev {
            emitted.entry(*tag).or_default().push(*tok);
        }
    }
    events
}

#[test]
fn an_arrival_costs_the_live_seats_its_prefill() {
    let Some(path) = skip_line() else { return };

    const CAPACITY: usize = 4;
    const RUNNING: u64 = 3;
    const WARMUP_TICKS: usize = 6;
    const STEADY_TICKS: usize = 6;
    const TICKS_AFTER: usize = 4;
    // High enough that no running seat finishes and hands back its slot before the arrival is admitted.
    const MAX_NEW: usize = 100;

    let eng = Engine::load(&path, CTX);
    let tk = Tokenizer::load(&eng.g);

    let short = [
        "The capital of France in one word is",
        "Roses are red and violets are blue",
        "In a distant galaxy a small probe drifted",
    ];
    let body = "The survey vessel logged the shoal, the bearing, and the tide on every watch, because the chart \
                disagreed with the sounder and the captain trusted neither without the other. ";
    let mut long_text = String::new();
    while tk.encode(&long_text, true).len() < 1000 {
        long_text.push_str(body);
    }

    // Initial pools must cover three seeds plus their reserve or `admit` refuses with `CannotHold`.
    let batch = new_engine(&eng, CAPACITY, 64, 64);
    let backend = SeatBackend::new(RealSeatEngine::new(batch), CAPACITY, SEED);
    let mut driver = SeatDriver::new(backend);

    let mut emitted: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for (i, text) in short.iter().enumerate() {
        let tag = i as u64;
        let prompt = tk.encode(text, true);
        driver.submit(SeatRequest { prompt, max_new: MAX_NEW, sampling: GREEDY, stop: NO_STOP, tag });
        emitted.insert(tag, Vec::new());
    }
    let arrival_tag = RUNNING;
    let long_prompt = tk.encode(&long_text, true);
    let long_len = long_prompt.len();
    assert!(long_len > 900, "the arrival should be a realistic long prompt, got {long_len} tokens");

    // Warm up: the first ticks pay for the first admissions and give the pool its pages.
    for _ in 0..WARMUP_TICKS {
        driver.tick();
        drain(&mut driver, &mut emitted);
    }
    assert_eq!(driver.live(), RUNNING as usize, "the seeds must all be live before the arrival is measured");

    let mut steady = Vec::new();
    for _ in 0..STEADY_TICKS {
        let t0 = Instant::now();
        driver.tick();
        steady.push(t0.elapsed());
        drain(&mut driver, &mut emitted);
    }
    let steady_median = median(steady.clone());

    let before: Vec<usize> = (0..RUNNING).map(|t| emitted[&t].len()).collect();

    // The arrival: submit, then tick once. That tick admits the seat and pays its prefill.
    driver.submit(SeatRequest {
        prompt: long_prompt,
        max_new: 8,
        sampling: GREEDY,
        stop: NO_STOP,
        tag: arrival_tag,
    });
    let t0 = Instant::now();
    driver.tick();
    let arrival_tick = t0.elapsed();
    let events = drain(&mut driver, &mut emitted);
    let admitted = events
        .iter()
        .any(|ev| matches!(ev, SeatEvent::Admitted { tag, .. } if *tag == arrival_tag));

    // Everyone keeps running afterwards.
    let mut after_steady = Vec::new();
    for _ in 0..TICKS_AFTER {
        let t0 = Instant::now();
        driver.tick();
        after_steady.push(t0.elapsed());
        drain(&mut driver, &mut emitted);
    }
    let after_median = median(after_steady.clone());

    let advanced = (0..RUNNING).all(|t| emitted[&t].len() > before[t as usize]);
    let ratio = arrival_tick.as_secs_f64() / steady_median.as_secs_f64().max(1e-9);

    println!(
        "fairness: running_seats={RUNNING} arrival_prompt_tokens={long_len} \
         steady_median={:.1}ms arrival_tick={:.1}ms ratio={:.1}x after_median={:.1}ms \
         admitted={admitted} live_tokens_before={before:?} live_tokens_after={:?}",
        steady_median.as_secs_f64() * 1e3,
        arrival_tick.as_secs_f64() * 1e3,
        ratio,
        after_median.as_secs_f64() * 1e3,
        (0..RUNNING).map(|t| emitted[&t].len()).collect::<Vec<_>>(),
    );

    assert!(admitted, "the arrival was never admitted; the measurement describes nothing");
    assert!(
        advanced,
        "the running seats stopped emitting after the arrival: before={before:?} after={:?}",
        (0..RUNNING).map(|t| emitted[&t].len()).collect::<Vec<_>>()
    );
}
