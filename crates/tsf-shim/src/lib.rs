//! Sweet IME's registered TSF entry point (`sweet_tsf.dll`).
//!
//! Applications load this small DLL. It loads the core named in `core.txt`
//! next to it (`sweet_tsf_core-<version>-<hash>.dll`; `sweet_tsf_core.dll` during
//! development) and forwards the text input processor to it. After an
//! update writes a new core and `core.txt`, running applications switch to
//! it the next time they get focus, without being restarted. See `shim.rs`.
//!
//! Register with `regsvr32 sweet_tsf.dll` (elevated).

#![cfg(windows)]
#![allow(non_snake_case)]

mod register;
mod shim;

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicIsize, AtomicU32, Ordering};

use windows::Win32::Foundation::{
    CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_POINTER, E_UNEXPECTED, HINSTANCE, HMODULE,
    MAX_PATH, S_FALSE, S_OK,
};
use windows::Win32::System::Com::{IClassFactory, IClassFactory_Impl};
use windows::Win32::System::LibraryLoader::{DisableThreadLibraryCalls, GetModuleFileNameW};
use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;
use windows_core::{BOOL, GUID, HRESULT, IUnknown, Interface, Ref, Result, implement};

pub const CLSID_SWEET_IME: GUID = GUID::from_u128(0x7e1d3c2a_5b8f_4c1e_9a3d_2f6b8c4e1a01);
pub const GUID_PROFILE: GUID = GUID::from_u128(0x7e1d3c2a_5b8f_4c1e_9a3d_2f6b8c4e1a02);
pub const DISPLAY_NAME: &str = "Sweet IME";
pub const LANGID_JAPANESE: u16 = 0x0411;

static DLL_INSTANCE: AtomicIsize = AtomicIsize::new(0);
static LOCKS: AtomicU32 = AtomicU32::new(0);

/// The full path of this DLL, or `None` when Windows cannot report it
/// completely. Callers must never fall back to a relative path: the host
/// application's current directory is not a trusted place to load from.
pub(crate) fn dll_path() -> Option<PathBuf> {
    let mut buf = [0u16; MAX_PATH as usize * 4];
    let module = HMODULE(DLL_INSTANCE.load(Ordering::Relaxed) as *mut c_void);
    let n = unsafe { GetModuleFileNameW(Some(module), &mut buf) } as usize;
    if n == 0 || n >= buf.len() {
        return None;
    }
    let path = PathBuf::from(String::from_utf16_lossy(&buf[..n]));
    path.is_absolute().then_some(path)
}

pub(crate) fn lock_module(lock: bool) {
    // Keep the count from going negative when LockServer calls are unbalanced.
    let _ = LOCKS.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
        Some(if lock {
            n.saturating_add(1)
        } else {
            n.saturating_sub(1)
        })
    });
}

/// Runs `f`, turning panics into `fallback`, for entry points that return a
/// raw `HRESULT` instead of `Result`.
pub(crate) fn guard_hr(f: impl FnOnce() -> HRESULT, fallback: HRESULT) -> HRESULT {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// Runs `f`, turning panics into `E_UNEXPECTED` so they never unwind into
/// the host application.
pub(crate) fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(_) => Err(windows::Win32::Foundation::E_UNEXPECTED.into()),
    }
}

#[unsafe(no_mangle)]
extern "system" fn DllMain(hinst: HINSTANCE, reason: u32, _reserved: *mut c_void) -> BOOL {
    if reason == DLL_PROCESS_ATTACH {
        DLL_INSTANCE.store(hinst.0 as isize, Ordering::Relaxed);
        unsafe {
            let _ = DisableThreadLibraryCalls(HMODULE(hinst.0));
        }
    }
    BOOL(1)
}

#[implement(IClassFactory)]
struct ClassFactory;

impl IClassFactory_Impl for ClassFactory_Impl {
    fn CreateInstance(
        &self,
        outer: Ref<IUnknown>,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> Result<()> {
        if ppv.is_null() || riid.is_null() {
            return Err(E_POINTER.into());
        }
        crate::guard(|| {
            unsafe { *ppv = std::ptr::null_mut() };
            if outer.is_some() {
                return Err(CLASS_E_NOAGGREGATION.into());
            }
            let unk: IUnknown = shim::Shim::new().into();
            unsafe { unk.query(riid, ppv).ok() }
        })
    }

    fn LockServer(&self, lock: BOOL) -> Result<()> {
        lock_module(lock.as_bool());
        Ok(())
    }
}

#[unsafe(no_mangle)]
unsafe extern "system" fn DllGetClassObject(
    rclsid: *const GUID,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || rclsid.is_null() || riid.is_null() {
        return E_POINTER;
    }
    guard_hr(
        || unsafe {
            *ppv = std::ptr::null_mut();
            if *rclsid != CLSID_SWEET_IME {
                return CLASS_E_CLASSNOTAVAILABLE;
            }
            let factory: IClassFactory = ClassFactory.into();
            factory.query(riid, ppv)
        },
        E_UNEXPECTED,
    )
}

#[unsafe(no_mangle)]
extern "system" fn DllCanUnloadNow() -> HRESULT {
    // Keep the core registry for the lifetime of the process once used.
    if LOCKS.load(Ordering::SeqCst) == 0 && !shim::has_loaded_core() {
        S_OK
    } else {
        S_FALSE
    }
}

#[unsafe(no_mangle)]
extern "system" fn DllRegisterServer() -> HRESULT {
    guard_hr(
        || match register::register() {
            Ok(()) => S_OK,
            Err(e) => {
                let _ = register::unregister();
                e.code()
            }
        },
        E_UNEXPECTED,
    )
}

#[unsafe(no_mangle)]
extern "system" fn DllUnregisterServer() -> HRESULT {
    guard_hr(
        || match register::unregister() {
            Ok(()) => S_OK,
            Err(e) => e.code(),
        },
        E_UNEXPECTED,
    )
}

/// Writes the file name of the core loaded most recently into `buf`
/// (UTF-16, `len` units) and returns its length. For the test harness.
#[unsafe(no_mangle)]
unsafe extern "system" fn SweetShimCoreName(buf: *mut u16, len: u32) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let name: Vec<u16> = shim::latest_core_name().encode_utf16().collect();
        if !buf.is_null() {
            let n = name.len().min(len as usize);
            unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), buf, n) };
        }
        name.len() as u32
    }))
    .unwrap_or(0)
}
