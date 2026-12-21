// SPDX-License-Identifier: AGPL-3.0-only
#![no_std]
#![no_main]
#[path = "../../examples/common/portable.rs"]
mod kernel;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop()
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    use core::hint::black_box;
    let _ = black_box(kernel::orbit(black_box(qtty::Second::new(60.))));
    loop {
        core::hint::spin_loop()
    }
}
