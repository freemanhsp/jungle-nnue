// Read-only adapter to the MIT snapshot, for FEN and full legal-set verification.
#[path = "../../reference-sources/misty-jungle/jungle_rust/src/engine.rs"]
#[allow(dead_code)]
mod engine;
use std::io::{self, BufRead};
fn main() {
    for line in io::stdin().lock().lines() {
        let fen = line.expect("stdin");
        let p = engine::state_from_fen(&fen).expect("valid FEN");
        println!("{}|{}|{}|{}|{:?}|{:?}", engine::to_fen(&p), p.turn,
            p.progress, p.movenum, p.squares, engine::legal_moves(&p));
    }
}
