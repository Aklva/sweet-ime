use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows_core::w;

pub(super) fn pump_for(ms: u64) {
    let t = std::time::Instant::now();
    unsafe {
        loop {
            let mut msg = MSG::default();
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if t.elapsed().as_millis() as u64 >= ms {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

pub(super) fn badge() -> Option<(bool, RECT)> {
    let pid = std::process::id();
    let mut after: Option<HWND> = None;
    unsafe {
        loop {
            let h = FindWindowExW(None, after, w!("SweetImeModeIndicator"), None).ok()?;
            let mut p = 0;
            GetWindowThreadProcessId(h, Some(&mut p));
            if p == pid {
                let mut rc = RECT::default();
                let _ = GetWindowRect(h, &mut rc);
                return Some((IsWindowVisible(h).as_bool(), rc));
            }
            after = Some(h);
        }
    }
}
