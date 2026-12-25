// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Propagate a state-transition matrix alongside a two-body trajectory.

#[path = "common/circular.rs"]
mod circular;

use principia::{propagate_stm_with, TwoBody, VariationalConfig};
use qtty::{dynamics::GM_EARTH, length::Kilometers, Second};

fn main() -> Result<(), principia::PrincipiaError> {
    let (initial, period) = circular::initial_state_and_period(Kilometers::new(7_000.0))?;
    let model = TwoBody::try_new(GM_EARTH)?;
    let config = VariationalConfig::try_new(Second::new(30.0))?;
    let quarter_period = period / 4.;
    let (final_state, phi) = propagate_stm_with(&model, initial, quarter_period, &(), &config)?;

    let [x, y, z] = final_state.position.as_array();
    println!("Position after a quarter orbit: [{x}, {y}, {z}]");
    println!(
        "STM first row (position derivatives [1], velocity derivatives [s]): {:?}",
        phi.as_array()[0]
    );
    Ok(())
}
