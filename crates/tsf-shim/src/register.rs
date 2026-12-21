//! COM server and TSF profile registration.

use crate::{CLSID_SWEET_IME, DISPLAY_NAME, GUID_PROFILE, LANGID_JAPANESE, dll_path};
use windows::Win32::Foundation::{
    E_ACCESSDENIED, E_FAIL, ERROR_FILE_NOT_FOUND, ERROR_SUCCESS, RPC_E_CHANGED_MODE, WIN32_ERROR,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
    CoUninitialize,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_LOCAL_MACHINE, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ, RegCloseKey,
    RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW,
};
use windows::Win32::UI::Input::KeyboardAndMouse::HKL;
use windows::Win32::UI::TextServices::{
    CLSID_TF_CategoryMgr, CLSID_TF_InputProcessorProfiles, GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    GUID_TFCAT_TIP_KEYBOARD, GUID_TFCAT_TIPCAP_COMLESS, GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
    GUID_TFCAT_TIPCAP_INPUTMODECOMPARTMENT, GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT, ITfCategoryMgr,
    ITfInputProcessorProfileMgr,
};
use windows_core::{GUID, HSTRING, PCWSTR, Result};

const CATEGORIES: &[GUID] = &[
    GUID_TFCAT_TIP_KEYBOARD,
    GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
    GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
    GUID_TFCAT_TIPCAP_COMLESS,
    GUID_TFCAT_TIPCAP_INPUTMODECOMPARTMENT,
];

fn clsid_key() -> String {
    format!("SOFTWARE\\Classes\\CLSID\\{{{:?}}}", CLSID_SWEET_IME)
}

fn check(e: WIN32_ERROR) -> Result<()> {
    if e == ERROR_SUCCESS {
        Ok(())
    } else {
        Err(e.to_hresult().into())
    }
}

fn set_string(key: HKEY, name: Option<&str>, value: &str) -> Result<()> {
    let wide: Vec<u16> = value.encode_utf16().chain(Some(0)).collect();
    let bytes = unsafe { std::slice::from_raw_parts(wide.as_ptr() as *const u8, wide.len() * 2) };
    let name_h = name.map(HSTRING::from);
    let name_p = name_h
        .as_ref()
        .map(|h| PCWSTR(h.as_ptr()))
        .unwrap_or(PCWSTR::null());
    check(unsafe { RegSetValueExW(key, name_p, None, REG_SZ, Some(bytes)) })
}

fn create_key(path: &str) -> Result<HKEY> {
    let mut key = HKEY::default();
    check(unsafe {
        RegCreateKeyExW(
            HKEY_LOCAL_MACHINE,
            &HSTRING::from(path),
            None,
            None,
            REG_OPTION_NON_VOLATILE,
            KEY_WRITE,
            None,
            &mut key,
            None,
        )
    })?;
    Ok(key)
}

fn register_server() -> Result<()> {
    let base = clsid_key();
    let key = create_key(&base)?;
    let r = set_string(key, None, DISPLAY_NAME);
    unsafe {
        let _ = RegCloseKey(key);
    }
    r?;
    let key = create_key(&format!("{base}\\InprocServer32"))?;
    let path = dll_path().ok_or_else(|| windows_core::Error::from(E_FAIL))?;
    let r = set_string(key, None, &path.to_string_lossy())
        .and_then(|_| set_string(key, Some("ThreadingModel"), "Apartment"));
    unsafe {
        let _ = RegCloseKey(key);
    }
    r
}

struct ComGuard(bool);

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe { CoUninitialize() };
        }
    }
}

fn init_com() -> Result<ComGuard> {
    let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    if hr.is_err() && hr != RPC_E_CHANGED_MODE {
        return Err(hr.into());
    }
    Ok(ComGuard(hr.is_ok()))
}

fn profile_absent(profiles: &ITfInputProcessorProfileMgr) -> bool {
    let Ok(iter) = (unsafe { profiles.EnumProfiles(LANGID_JAPANESE) }) else {
        return false;
    };
    let mut item = [Default::default(); 1];
    let mut fetched = 0u32;
    loop {
        let hr = unsafe { iter.Next(&mut item, &mut fetched) };
        if hr.is_err() || fetched == 0 {
            return true;
        }
        if item[0].clsid == CLSID_SWEET_IME && item[0].guidProfile == GUID_PROFILE {
            return false;
        }
    }
}

fn is_absent_error(
    err: &windows_core::Error,
    profiles: Option<&ITfInputProcessorProfileMgr>,
) -> bool {
    let code = err.code();
    if code == ERROR_FILE_NOT_FOUND.to_hresult() {
        return true;
    }
    if code != E_ACCESSDENIED
        && let Some(profiles) = profiles
        && profile_absent(profiles)
    {
        return true;
    }
    false
}

/// The icon the settings app chose for the language profile: the first icon
/// in `profile-icon.ico` in the install folder, one level above the `x64` or
/// `x86` folder of this DLL. Without it, the profile uses this DLL's icon.
fn profile_icon_file(dll: &std::path::Path) -> Option<std::path::PathBuf> {
    let icon = dll.parent()?.parent()?.join(PROFILE_ICON_FILE);
    icon.is_file().then_some(icon)
}

/// Kept in sync with `sweet-settings`, which writes the file.
const PROFILE_ICON_FILE: &str = "profile-icon.ico";

pub fn register() -> Result<()> {
    let _com = init_com()?;
    register_server()?;
    let path = dll_path().ok_or_else(|| windows_core::Error::from(E_FAIL))?;
    let icon = profile_icon_file(&path).unwrap_or(path);
    let icon: Vec<u16> = icon.to_string_lossy().encode_utf16().collect();
    let name: Vec<u16> = DISPLAY_NAME.encode_utf16().collect();
    unsafe {
        let profiles: ITfInputProcessorProfileMgr =
            CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)?;
        profiles.RegisterProfile(
            &CLSID_SWEET_IME,
            LANGID_JAPANESE,
            &GUID_PROFILE,
            &name,
            &icon,
            0,
            HKL::default(),
            0,
            true,
            0,
        )?;
        let cats: ITfCategoryMgr =
            CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)?;
        for cat in CATEGORIES {
            cats.RegisterCategory(&CLSID_SWEET_IME, cat, &CLSID_SWEET_IME)?;
        }
    }
    Ok(())
}

pub fn unregister() -> Result<()> {
    let _com = init_com()?;
    unsafe {
        let profiles: ITfInputProcessorProfileMgr =
            CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER)?;
        let cats: ITfCategoryMgr =
            CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)?;
        for cat in CATEGORIES {
            if let Err(e) = cats.UnregisterCategory(&CLSID_SWEET_IME, cat, &CLSID_SWEET_IME)
                && !is_absent_error(&e, Some(&profiles))
            {
                return Err(e);
            }
        }
        if let Err(e) =
            profiles.UnregisterProfile(&CLSID_SWEET_IME, LANGID_JAPANESE, &GUID_PROFILE, 0)
            && !is_absent_error(&e, Some(&profiles))
        {
            return Err(e);
        }
        let e = RegDeleteTreeW(HKEY_LOCAL_MACHINE, &HSTRING::from(clsid_key()));
        if e != ERROR_SUCCESS && e != ERROR_FILE_NOT_FOUND {
            return Err(e.to_hresult().into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn clsid_key_format() {
        assert_eq!(
            super::clsid_key(),
            r"SOFTWARE\Classes\CLSID\{7E1D3C2A-5B8F-4C1E-9A3D-2F6B8C4E1A01}"
        );
    }
}
