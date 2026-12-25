// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Adaptive two-body orbit propagation with DOPRI5 tolerances.

#[path = "common/circular.rs"]
mod circular;

use principia::{dopri5_propagate, IntegratorTolerances, TwoBody};
use qtty::tolerances::{AbsoluteTolerancePosition, AbsoluteToleranceVelocity, RelativeTolerance};
use qtty::{dynamics::GM_EARTH, length::Kilometers};

fn tolerances() -> IntegratorTolerances {
    IntegratorTolerances {
        rel: RelativeTolerance::new(1.0e-12),
        abs_pos: [AbsoluteTolerancePosition::new_km(1.0e-9); 3],
        abs_vel: [AbsoluteToleranceVelocity::new_km_s(1.0e-12); 3],
    }
}

fn main() -> Result<(), principia::PrincipiaError> {
    let (initial, period) = circular::initial_state_and_period(Kilometers::new(7_200.0))?;
    let model = TwoBody::try_new(GM_EARTH)?;
    let final_state = dopri5_propagate(&model, initial, period, tolerances(), &())?;

    println!("Adaptive DOPRI5 propagation over one orbital period.");
    println!(
        "Final epoch offset: {:.3}",
        final_state.epoch - initial.epoch
    );
    let [x, y, z] = final_state.position.as_array();
    println!("Final position: [{x}, {y}, {z}]");
    let [x, y, z] = final_state.velocity.as_array();
    println!("Final velocity: [{x}, {y}, {z}]");
    Ok(())
}
