// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Fixed-step two-body orbit propagation with RK4.

#[path = "common/circular.rs"]
mod circular;

use principia::{Rk4, Stepper, TwoBody};
use qtty::{dynamics::GM_EARTH, length::Kilometers, Second};

fn main() -> Result<(), principia::PrincipiaError> {
    let (initial, period) = circular::initial_state_and_period(Kilometers::new(7_000.0))?;
    let model = TwoBody::try_new(GM_EARTH)?;
    let rk4 = Rk4;
    let step = Second::new(10.0);
    // Rounding leaves a time offset, so the final separation includes orbital motion.
    let steps = (period / step).round().value() as usize;

    let mut state = initial;
    for _ in 0..steps {
        state = rk4.step(&model, &state, step, &())?;
    }

    let separation = (state.position - initial.position).magnitude();

    println!(
        "Propagated {:.1} with fixed-step RK4 (period = {period:.3}).",
        state.epoch - initial.epoch
    );
    let [x, y, z] = state.position.as_array();
    println!("Final position: [{x}, {y}, {z}]");
    println!("Distance from start after ~1 orbit: {:.6}", separation);
    Ok(())
}
